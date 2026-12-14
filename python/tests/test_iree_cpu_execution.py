"""Exercise IREE-compiled CPU segments through both execution modes."""

import gc

import pytest
import torch

_LIB = torch.library.Library("kashi_iree_cpu_execution", "FRAGMENT")
_LIB.define("write(Tensor(a!) out, Tensor value) -> ()")


def _write(out, value):
    """Apply the custom operator's in-place write."""
    out.copy_(value)


_LIB.impl("write", _write, "CompositeExplicitAutograd")


@torch.library.register_fake("kashi_iree_cpu_execution::write", lib=_LIB)
def _fake_write(out, value):
    """Describe the mutation boundary without touching fake tensor storage."""


@pytest.mark.parametrize(
    "mode", [None, "native", "iree"], ids=["default", "native", "iree"]
)
def test_cpu_dynamic_graph_executes_compiled_segments(tmp_path, monkeypatch, mode):
    """Dynamic CPU tensors must execute IREE code rather than the FX driver alone."""
    from kashi.iree_backend import compile_iree_fx

    if mode is None:
        monkeypatch.delenv("KASHI_IREE_EXECUTION", raising=False)
    else:
        monkeypatch.setenv("KASHI_IREE_EXECUTION", mode)
    torch._dynamo.reset()
    compilations = []

    def backend(gm, example_inputs):
        compilation = compile_iree_fx(gm, output_dir=tmp_path)
        compilations.append(compilation)
        return compilation.graph.forward

    def model(x):
        return torch.ops.aten.neg.default(torch.ops.aten.relu.default(x))

    compiled = torch.compile(model, backend=backend, dynamic=True, fullgraph=True)
    for rows in (31, 7, 400):
        x = torch.linspace(-2, 2, rows * 13).reshape(rows, 13)
        torch.testing.assert_close(compiled(x), model(x))
    assert compilations and compilations[0].vmfb_path is not None


@pytest.mark.parametrize("mode", ["native", "iree"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_matmul_matches_torch(tmp_path, monkeypatch, mode, dtype):
    """A tiled CPU dispatch must compute all of a matrix product."""
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", mode)
    torch._dynamo.reset()

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(a, b):
        return torch.ops.aten.mm.default(a, b)

    torch.manual_seed(42)
    a, b = torch.randn(31, 64, dtype=dtype), torch.randn(64, 48, dtype=dtype)
    actual = torch.compile(model, backend=backend, fullgraph=True)(a, b)
    torch.testing.assert_close(actual, model(a, b))


@pytest.mark.parametrize("mode", ["native", "iree"])
def test_cpu_custom_op_boundary_preserves_mutation(tmp_path, monkeypatch, mode):
    """A custom CPU mutation observes the preceding compiled segment's output."""
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", mode)
    torch._dynamo.reset()

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(x, out):
        value = torch.ops.aten.relu.default(x)
        torch.ops.kashi_iree_cpu_execution.write.default(out, value)
        return torch.ops.aten.neg.default(out)

    x = torch.linspace(-2, 2, 80).reshape(10, 8)
    out = torch.empty_like(x)
    actual = torch.compile(model, backend=backend, fullgraph=True)(x, out)
    torch.testing.assert_close(out, torch.relu(x))
    torch.testing.assert_close(actual, -torch.relu(x))


@pytest.mark.parametrize("mode", ["native", "iree"])
def test_cpu_dense_internal_views_fuse_across_shape_changes(
    tmp_path, monkeypatch, mode
):
    """Dense views compose with arithmetic in one segment at changing shapes."""
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", mode)
    compilations = []

    def backend(gm, example_inputs):
        compiled = compile_iree_fx(gm, output_dir=tmp_path)
        compilations.append(compiled)
        return compiled.graph.forward

    def model(x, rows):
        columns = torch.ops.aten.select.int(rows, 0, 0)
        columns = torch.ops.aten.unsqueeze.default(columns, -1)
        features = torch.ops.aten.neg.default(x).view(-1, 2, 4).reshape(-1, 8)
        return columns + features

    compiled = torch.compile(model, backend=backend, dynamic=False, fullgraph=True)
    for n in (5, 9):
        x = torch.arange(n * 8, dtype=torch.float32).view(n, 8)
        rows = torch.arange(n * 3, dtype=torch.float32).view(3, n)
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_dynamic(rows, 1)
        torch.testing.assert_close(compiled(x, rows), model(x, rows))
    [compilation] = compilations
    driver = (compilation.artifact_dir / "driver.mlir").read_text()
    assert driver.count("call @segment_") == 1
    assert not any(
        f"torch.aten.{op}" in driver
        for op in ("view", "reshape", "select", "unsqueeze")
    )


@pytest.mark.parametrize("mode", ["native", "iree"])
@pytest.mark.parametrize("returns_view", [False, True], ids=["internal", "escaping"])
def test_cpu_view_keeps_alias_across_driver_write(
    tmp_path, monkeypatch, mode, returns_view
):
    """The view must still see writes to its base and alias the returned base."""
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", mode)

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(x, replacement):
        base = torch.ops.aten.neg.default(x)
        view = base.view(2, 4)
        torch.ops.kashi_iree_cpu_execution.write.default(base, replacement)
        result = view + 1
        return (result, base, view) if returns_view else result

    x = torch.arange(8, dtype=torch.float32)
    replacement = x + 20
    actual = torch.compile(model, backend=backend, fullgraph=True)(x, replacement)
    expected = replacement.view(2, 4) + 1
    if returns_view:
        actual, base, view = actual
        base[3] = 123
        assert view[0, 3].item() == 123
    torch.testing.assert_close(actual, expected)


def test_cpu_strided_select_stays_in_driver(tmp_path, monkeypatch):
    """Selecting an inner axis leaves a strided alias, not a dense row."""
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", "iree")
    compilations = []

    def backend(gm, example_inputs):
        compiled = compile_iree_fx(gm, output_dir=tmp_path)
        compilations.append(compiled)
        return compiled.graph.forward

    def model(x):
        return torch.ops.aten.neg.default(torch.ops.aten.select.int(x, 1, 1))

    x = torch.arange(24, dtype=torch.float32).view(4, 6)
    torch.testing.assert_close(
        torch.compile(model, backend=backend, fullgraph=True)(x), model(x)
    )
    [compilation] = compilations
    driver = (compilation.artifact_dir / "driver.mlir").read_text()
    assert "torch.aten.select.int" in driver


@pytest.mark.parametrize("mode", ["native", "iree"])
@pytest.mark.parametrize("strided", [False, True], ids=["dense", "strided"])
def test_cpu_dtype_changes_preserve_rounding(tmp_path, monkeypatch, mode, strided):
    """Compiling through casts must preserve rounding and accept strided inputs."""
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", mode)
    torch._dynamo.reset()

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(x):
        return x.to(torch.bfloat16).float() + 1.0

    x = torch.linspace(-3.1, 3.2, 80).reshape(10, 8)
    if strided:
        x = x[:, ::2]
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    torch.testing.assert_close(compiled(x), model(x), rtol=0, atol=0)


def test_cpu_runtime_accepts_noncontiguous_input(tmp_path, monkeypatch):
    """The IREE bridge packs strided CPU input without changing its values."""
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", "iree")
    torch._dynamo.reset()

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(x):
        return torch.ops.aten.relu.default(x)

    x = torch.linspace(-2, 2, 80).reshape(10, 8).t()
    actual = torch.compile(model, backend=backend, fullgraph=True)(x)
    torch.testing.assert_close(actual, model(x))


def test_cpu_runtime_runs_aligned_slice(tmp_path, monkeypatch):
    """A view that starts mid-allocation still runs when its address is aligned."""
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", "iree")
    torch._dynamo.reset()

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(x):
        return torch.ops.aten.relu.default(x)

    # Skipping 16 floats (64 bytes) keeps the view's address 64-byte aligned.
    x = torch.linspace(-2, 2, 4096 + 16)[16:]
    assert x.data_ptr() % 64 == 0
    actual = torch.compile(model, backend=backend, fullgraph=True)(x)
    torch.testing.assert_close(actual, model(x))


def test_cpu_runtime_output_survives_compilation_teardown(tmp_path, monkeypatch):
    """Copied results remain usable after the VM and its device are released."""
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", "iree")
    torch._dynamo.reset()

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(x):
        return torch.ops.aten.neg.default(torch.ops.aten.relu.default(x))

    x = torch.linspace(-2, 2, 5200).reshape(400, 13)
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    actual = compiled(x)
    del compiled
    torch._dynamo.reset()
    gc.collect()
    torch.testing.assert_close(actual, model(x))
