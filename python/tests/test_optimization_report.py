"""Count real native rewrites and report successful FX compilations."""

import json
import re
from datetime import UTC, datetime

import pytest
import torch
from kashi import _native
from kashi.iree_backend import compile_iree_backend, compile_iree_fx
from test_embedded_iree import _check_packed_rms_norm_and_rope
from torch._subclasses.fake_tensor import FakeTensorMode

_ZERO_COUNTS = {
    "kashi-eliminate-redundant-resize": 0,
    "kashi-fold-identity-dtype-casts": 0,
    "kashi-fold-inverse-views": 0,
    "kashi-fuse-residual-fp8-quant": 0,
    "kashi-fuse-sibling-epilogue": 0,
    "kashi-fuse-sibling-pointwise": 0,
    "kashi-fuse-whole-head-rope": 0,
    "kashi-localize-index-generators": 0,
    "kashi-sink-rotary-normalization": 0,
}
_REWRITE_COUNTS = _ZERO_COUNTS | {
    "kashi-eliminate-redundant-resize": 1,
    "kashi-fold-identity-dtype-casts": 2,
    "kashi-fold-inverse-views": 1,
}
_REWRITE_MODULE = """module {
  func.func @main(%x: !torch.vtensor<[2,2],f32>) -> !torch.vtensor<[2,2],f32> {
    %two = torch.constant.int 2
    %four = torch.constant.int 4
    %dtype = torch.constant.int 6
    %false = torch.constant.bool false
    %none = torch.constant.none
    %contiguous = torch.constant.int 0
    %matrix = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %vector = torch.prim.ListConstruct %four : (!torch.int) -> !torch.list<int>
    %base = torch.aten.clone %x, %contiguous : !torch.vtensor<[2,2],f32>, !torch.int -> !torch.vtensor<[2,2],f32>
    %flat = torch.aten.view %base, %vector {kashi.dense_view} : !torch.vtensor<[2,2],f32>, !torch.list<int> -> !torch.vtensor<[4],f32>
    %restored = torch.aten.view %flat, %matrix {kashi.dense_view} : !torch.vtensor<[4],f32>, !torch.list<int> -> !torch.vtensor<[2,2],f32>
    %identity = torch.aten.reshape %restored, %matrix {kashi.dense_view} : !torch.vtensor<[2,2],f32>, !torch.list<int> -> !torch.vtensor<[2,2],f32>
    %cast1 = torch.aten.to.dtype %identity, %dtype, %false, %false, %none : !torch.vtensor<[2,2],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2,2],f32>
    %cast2 = torch.aten.to.dtype %cast1, %dtype, %false, %false, %none : !torch.vtensor<[2,2],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2,2],f32>
    %out = torch.aten.neg %cast2 : !torch.vtensor<[2,2],f32> -> !torch.vtensor<[2,2],f32>
    return %out : !torch.vtensor<[2,2],f32>
  }
}"""


@pytest.fixture(autouse=True)
def _report_environment(tmp_path, monkeypatch):
    """Keep persistent reports isolated and force CPU execution for FX tests."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KASHI_OPTIMIZATION_REPORT", "1")
    monkeypatch.setenv("KASHI_IREE_EXECUTION", "native")


def _fx_graph(*, rewrites=False, driver_only=False):
    """Retain real identity operations that tracing would otherwise fold away."""
    graph = torch.fx.Graph()
    with FakeTensorMode():
        example = torch.zeros(2, 2)
        value = graph.placeholder("x")
        value.meta["val"] = example

        def apply(op, *args, **kwargs):
            node = graph.call_function(op, (value, *args), kwargs)
            node.meta["val"] = op(value.meta["val"], *args, **kwargs)
            return node

        if rewrites:
            # Resize elimination needs a producer with proven row-major layout.
            value = apply(
                torch.ops.aten.clone.default, memory_format=torch.contiguous_format
            )
        elif not driver_only:
            value = apply(torch.ops.aten.neg.default)
        if rewrites:
            value = apply(torch.ops.aten.view.default, [4])
            value = apply(torch.ops.aten.view.default, [2, 2])
            value = apply(torch.ops.aten.reshape.default, [2, 2])
            for _ in range(2):
                value = apply(
                    torch.ops.aten.to.dtype, torch.float32, False, False, None
                )
            value = apply(torch.ops.aten.neg.default)
        graph.output(value)
    return torch.fx.GraphModule(torch.nn.Module(), graph)


def _reports(directory):
    return sorted(directory.glob("kashi-optimization-report-*.md"))


def _report_rows(report):
    """Read the user-visible table, retaining order for sorting assertions."""
    rows = []
    for line in report.read_text().splitlines():
        if line.startswith("| kashi-"):
            _, name, count, _ = line.split("|")
            rows.append((name.strip(), int(count.strip())))
    return rows


def test_native_prepartition_counts_are_exact_and_local(tmp_path):
    """Count candidates, not pass invocations, and reset totals on the next call."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _native.compile_iree(
        _REWRITE_MODULE,
        str(first),
        target="llvm-cpu",
        collect_optimization_counts=True,
    )
    assert (
        json.loads((first / "optimization-counts.json").read_text()) == _REWRITE_COUNTS
    )
    _native.compile_iree(
        "module { func.func @main() { return } }",
        str(second),
        target="llvm-cpu",
        collect_optimization_counts=True,
    )
    assert json.loads((second / "optimization-counts.json").read_text()) == _ZERO_COUNTS
    assert not _reports(tmp_path)


def test_native_failure_does_not_publish_counts(tmp_path):
    with pytest.raises(RuntimeError, match="parse"):
        _native.compile_iree(
            "module { invalid",
            str(tmp_path),
            target="llvm-cpu",
            collect_optimization_counts=True,
        )
    assert not (tmp_path / "optimization-counts.json").exists()
    assert not _reports(tmp_path)


def test_fx_report_orders_real_counts_and_includes_zeros(tmp_path):
    """A completed executable reports all passes, with lexical ordering for ties."""
    before = datetime.now(UTC)
    graph = _fx_graph(rewrites=True)
    compilation = compile_iree_fx(graph, output_dir=tmp_path / "artifacts")
    after = datetime.now(UTC)
    x = torch.tensor([[-2.0, 1.0], [3.0, -4.0]])
    torch.testing.assert_close(compilation.graph(x), -x)
    (report,) = _reports(tmp_path)
    assert _report_rows(report) == [
        ("kashi-fold-identity-dtype-casts", 2),
        ("kashi-eliminate-redundant-resize", 1),
        ("kashi-fold-inverse-views", 1),
        ("kashi-fuse-residual-fp8-quant", 0),
        ("kashi-fuse-sibling-epilogue", 0),
        ("kashi-fuse-sibling-pointwise", 0),
        ("kashi-fuse-whole-head-rope", 0),
        ("kashi-localize-index-generators", 0),
        ("kashi-sink-rotary-normalization", 0),
    ]
    match = re.fullmatch(
        r"kashi-optimization-report-(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}-\d{6})Z-[A-Za-z0-9_-]+\.md",
        report.name,
    )
    assert match is not None
    timestamp = datetime.strptime(match[1], "%Y-%m-%d_%H-%M-%S-%f").replace(tzinfo=UTC)
    assert before <= timestamp <= after
    text = report.read_text()
    assert timestamp.isoformat() in text
    assert graph.__class__.__name__ in text
    assert str(compilation.artifact_dir) in text
    assert "native" in text
    assert not _reports(compilation.artifact_dir)
    assert (
        json.loads((compilation.artifact_dir / "optimization-counts.json").read_text())
        == _REWRITE_COUNTS
    )


@pytest.mark.usefixtures("isolated_dynamo")
def test_fx_report_counts_sibling_merges_and_resets(tmp_path):
    def model(x, residual):
        summed = x.float() + residual.float()
        rounded = summed.to(torch.bfloat16)
        variance = summed.pow(2).mean(-1, keepdim=True)
        normalized = (summed * torch.rsqrt(variance + 1e-6)).to(torch.bfloat16)
        return rounded, normalized

    compilations = []

    def backend(graph, example_inputs):
        compilation = compile_iree_fx(graph, output_dir=tmp_path / "first")
        compilations.append(compilation)
        return compilation.graph.forward

    x = torch.arange(-16, 16, dtype=torch.float32).reshape(2, 16).to(torch.bfloat16) / 8
    residual = torch.full_like(x, 0.375)
    compiled = torch.compile(model, backend=backend, dynamic=False, fullgraph=True)
    actual = compiled(x, residual)
    expected = model(x, residual)
    assert torch.equal(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])
    (first_report,) = _reports(tmp_path)
    original = first_report.read_text()
    rows = _report_rows(first_report)
    assert rows[0] == ("kashi-fuse-sibling-epilogue", 1)
    assert dict(rows) == _ZERO_COUNTS | {"kashi-fuse-sibling-epilogue": 1}

    compile_iree_fx(_fx_graph(), output_dir=tmp_path / "second")
    (second_report,) = (path for path in _reports(tmp_path) if path != first_report)
    assert dict(_report_rows(second_report)) == _ZERO_COUNTS
    assert first_report.read_text() == original


def test_two_fx_compilations_get_unique_reports_without_count_leakage(
    tmp_path, monkeypatch
):
    """Even equal clock readings must never overwrite an earlier report."""
    from kashi import iree_backend

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 20, 12, 34, 56, 123456, tzinfo=UTC)

    monkeypatch.setattr(iree_backend, "datetime", FixedClock)
    first = compile_iree_fx(_fx_graph(rewrites=True), output_dir=tmp_path / "artifacts")
    (first_report,) = _reports(tmp_path)
    original = first_report.read_text()
    second = compile_iree_fx(_fx_graph(), output_dir=tmp_path / "artifacts")
    second_report = next(path for path in _reports(tmp_path) if path != first_report)
    assert len(_reports(tmp_path)) == 2
    assert first_report.read_text() == original
    assert dict(_report_rows(first_report)) == _REWRITE_COUNTS
    assert dict(_report_rows(second_report)) == _ZERO_COUNTS
    assert first.artifact_dir != second.artifact_dir


@pytest.mark.parametrize("value", [None, "", "0"])
def test_disabled_flag_does_not_collect_or_create_reports(tmp_path, monkeypatch, value):
    """Disabled values avoid both the native count artifact and the final report."""
    if value is None:
        monkeypatch.delenv("KASHI_OPTIMIZATION_REPORT", raising=False)
    else:
        monkeypatch.setenv("KASHI_OPTIMIZATION_REPORT", value)
    compilation = compile_iree_fx(
        _fx_graph(rewrites=True), output_dir=tmp_path / "artifacts"
    )
    torch.testing.assert_close(compilation.graph(torch.ones(2, 2)), -torch.ones(2, 2))
    assert not (compilation.artifact_dir / "optimization-counts.json").exists()
    assert not _reports(tmp_path)


@pytest.mark.parametrize("initial,changed", [("1", "0"), ("0", "1")])
def test_reporting_flag_is_captured_once_per_compilation(
    tmp_path, monkeypatch, initial, changed
):
    """Environment changes during real native compilation do not alter its contract."""
    real_compile = _native.compile_iree
    monkeypatch.setenv("KASHI_OPTIMIZATION_REPORT", initial)

    def compile_and_change_flag(*args, **kwargs):
        result = real_compile(*args, **kwargs)
        monkeypatch.setenv("KASHI_OPTIMIZATION_REPORT", changed)
        return result

    monkeypatch.setattr(_native, "compile_iree", compile_and_change_flag)
    compilation = compile_iree_fx(
        _fx_graph(driver_only=True), output_dir=tmp_path / "artifacts"
    )
    if initial == "1":
        (report,) = _reports(tmp_path)
        assert dict(_report_rows(report)) == _ZERO_COUNTS
        assert (compilation.artifact_dir / "optimization-counts.json").is_file()
    else:
        assert not _reports(tmp_path)
        assert not (compilation.artifact_dir / "optimization-counts.json").exists()


@pytest.mark.parametrize("value", ["1", "false", "00", " "])
def test_driver_only_success_reports_zero_applications(tmp_path, monkeypatch, value):
    """Any nonempty value other than 0 enables reports even without kernels."""
    monkeypatch.setenv("KASHI_OPTIMIZATION_REPORT", value)
    compilation = compile_iree_fx(
        _fx_graph(driver_only=True), output_dir=tmp_path / "artifacts"
    )
    x = torch.ones(2, 2)
    assert compilation.graph(x) is x
    assert not (compilation.artifact_dir / "module.vmfb").exists()
    (report,) = _reports(tmp_path)
    assert _report_rows(report) == list(_ZERO_COUNTS.items())


def test_backend_execution_does_not_report_again_and_report_outlives_workspace(
    tmp_path,
):
    """Dynamo's cached callable emits only its compilation's persistent report."""
    backend = compile_iree_backend(_fx_graph(), [torch.ones(2, 2)])
    (report,) = _reports(tmp_path)
    x = torch.ones(2, 2)
    for _ in range(2):
        torch.testing.assert_close(backend(x), -x)
    assert _reports(tmp_path) == [report]
    backend._workspace.cleanup()
    assert report.is_file()
    assert not backend.compilation.artifact_dir.exists()


def test_failed_compilation_does_not_create_report(tmp_path, monkeypatch):
    """Invalid execution configuration cannot publish successful counts."""
    monkeypatch.setenv("KASHI_IREE_EXECUTION", "invalid")
    with pytest.raises(ValueError, match="Invalid KASHI_IREE_EXECUTION"):
        compile_iree_fx(_fx_graph(), output_dir=tmp_path / "artifacts")
    assert not _reports(tmp_path)
    assert not list((tmp_path / "artifacts").glob("*/optimization-counts.json"))


@pytest.mark.parametrize("driver_only", [False, True])
def test_failed_fx_reconstruction_does_not_create_report(
    tmp_path, monkeypatch, driver_only
):
    """Even native success is insufficient until the executable FX graph rebuilds."""
    from kashi import iree_backend

    def fail_rebuild(*args, **kwargs):
        raise NotImplementedError("injected reconstruction failure")

    monkeypatch.setattr(iree_backend, "rebuild_fx", fail_rebuild)
    with pytest.raises(NotImplementedError, match="injected reconstruction failure"):
        compile_iree_fx(
            _fx_graph(driver_only=driver_only), output_dir=tmp_path / "artifacts"
        )
    assert not _reports(tmp_path)
    assert list((tmp_path / "artifacts").glob("*/optimization-counts.json"))


def test_report_write_failure_removes_partial_file(tmp_path, monkeypatch):
    """Disk failure propagates without leaving a misleading truncated report."""
    from kashi import iree_backend

    real_temporary_file = iree_backend.tempfile.NamedTemporaryFile

    class FailingReport:
        def __init__(self, report):
            self.report = report
            self.name = report.name

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.report.close()

        def write(self, text):
            self.report.write(text[:20])
            self.report.flush()
            raise OSError("injected report write failure")

    def fail_report_file(*args, **kwargs):
        return FailingReport(real_temporary_file(*args, **kwargs))

    monkeypatch.setattr(iree_backend.tempfile, "NamedTemporaryFile", fail_report_file)
    with pytest.raises(OSError, match="injected report write failure"):
        compile_iree_fx(_fx_graph(driver_only=True), output_dir=tmp_path / "artifacts")
    assert not _reports(tmp_path)
    assert {path.name for path in tmp_path.iterdir()} == {"artifacts"}


@pytest.mark.usefixtures("isolated_dynamo")
def test_decomposed_packed_qk_reports_two_real_fusions(tmp_path, monkeypatch):
    """Use the packed CPU parity regression, including its actual decomposition."""
    _check_packed_rms_norm_and_rope(
        tmp_path / "artifacts", monkeypatch, "partial-mrope", "llvm-cpu", 3, "clean"
    )
    (report,) = _reports(tmp_path)
    counts = dict(_report_rows(report))
    assert counts["kashi-fuse-whole-head-rope"] == 2
    assert counts["kashi-localize-index-generators"] > 0
    assert counts["kashi-fuse-sibling-pointwise"] > 0
    assert set(counts) == set(_ZERO_COUNTS)
