import json
import os
import shutil

import pytest
import torch
from gpu_test_utils import cuda_codegen_only
from kashi.iree_backend import compile_iree_fx
from kashi.iree_cpu import create_cpu_kernel
from kashi.iree_cuda import create_cuda_kernel
from kashi.iree_dispatch import _create_kernel, _KernelManifest
from kashi.iree_hip import create_hip_kernel
from kashi.iree_reassembly import IreeKernel


def _record():
    return {
        "stable": "kashi_kernel_0",
        "file": "missing-image.so",
        "entry": "linked_entry",
        "arguments": [
            {"access": "readonly", "shape": [None], "element": "f32"},
            {"scalar": "index"},
            {"access": "writeonly", "shape": [None], "element": "f32"},
        ],
        "binding_alignments": [64, 16],
        "constant_count": 4,
        "offset_words": [1, 2],
        "workgroup_size": [1, 1, 1],
        "local_memory_bytes": 0,
        "grid": [1, 1, 1],
    }


def _write_manifest(directory, record):
    (directory / "kernel_manifest.json").write_text(
        json.dumps({"original": {"alias": record}})
    )


@pytest.mark.parametrize("field", _record())
def test_missing_metadata_requires_recompilation(tmp_path, field):
    record = _record()
    del record[field]
    _write_manifest(tmp_path, record)
    with pytest.raises(
        RuntimeError, match=rf"CPU export original::alias:.*{field}.*recompile"
    ):
        create_cpu_kernel("original", "alias", artifact_dir=tmp_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("file", ""),
        ("file", "../kernel.so"),
        ("entry", "linked\0suffix"),
        ("entry", None),
        ("stable", 42),
        ("arguments", {}),
        ("arguments", [None]),
        ("arguments", [{"scalar": "f64"}]),
        ("arguments", [{"scalar": "i32", "access": "readonly"}]),
        ("arguments", [{"access": "read", "shape": [], "element": "f32"}]),
        ("arguments", [{"access": "readonly", "shape": [-1], "element": "f32"}]),
        ("arguments", [{"access": "readonly", "shape": [True], "element": "i8"}]),
        ("arguments", [{"access": "readonly", "shape": [], "element": "i4"}]),
        ("binding_alignments", [64]),
        ("binding_alignments", [64, 0]),
        ("binding_alignments", [3, 16]),
        ("binding_alignments", [True, 16]),
        ("binding_alignments", [1 << 64, 16]),
        ("constant_count", 3),
        ("constant_count", 5),
        ("constant_count", -1),
        ("constant_count", 1 << 32),
        ("offset_words", [0, 0]),
        ("offset_words", [2, 1]),
        ("offset_words", [-1, 1]),
        ("offset_words", [0, 4]),
        ("workgroup_size", [1, 2]),
        ("workgroup_size", [0, 1, 1]),
        ("workgroup_size", [1, 1 << 32, 1]),
        ("local_memory_bytes", -1),
        ("grid", [1, 2]),
        ("grid", [-1, 0, 0]),
        ("grid", [0, 1 << 32, 1]),
        ("grid", [1, 1, 1.5]),
        ("grid", {"file": "grid.so", "entry": "grid", "workload_count": 1}),
        ("grid", {"file": "grid.o", "entry": "grid", "workload_count": 1}),
        ("grid", {"file": "grid.bc", "entry": "grid"}),
        ("grid", {"file": "grid.bc", "entry": "grid", "workload_count": -1}),
        ("grid", {"file": "", "entry": "grid", "workload_count": 1}),
        ("grid", {"file": "grid.bc", "entry": "", "workload_count": 1}),
    ],
)
def test_invalid_layout_rejected_before_loading_images(tmp_path, field, value):
    _write_manifest(tmp_path, _record() | {field: value})
    with pytest.raises(
        RuntimeError, match=rf"CPU export original::alias:.*{field}.*recompile"
    ):
        create_cpu_kernel("original", "alias", artifact_dir=tmp_path)


@pytest.mark.parametrize("manifest", [None, "{", "[]", '{"original": {"alias": []}}'])
def test_unreadable_manifest_reports_requested_export(tmp_path, manifest):
    if manifest is not None:
        (tmp_path / "kernel_manifest.json").write_text(manifest)
    with pytest.raises(RuntimeError, match="CPU export original::alias:.*recompile"):
        create_cpu_kernel("original", "alias", artifact_dir=tmp_path)


@pytest.mark.parametrize(
    ("create", "backend", "file"),
    [
        (create_cuda_kernel, "CUDA", "missing.ptx"),
        (create_hip_kernel, "HIP", "missing.hsaco"),
    ],
)
def test_gpu_image_error_identifies_original_export(tmp_path, create, backend, file):
    _write_manifest(tmp_path, _record() | {"file": file})
    with pytest.raises(
        RuntimeError, match=rf"{backend} export original::alias:.*{file}"
    ):
        create("original", "alias", artifact_dir=tmp_path)


def _bind(tmp_path, launch, **fields):
    _write_manifest(tmp_path, _record() | fields)
    manifest = _KernelManifest(tmp_path, "cpu")
    record = manifest.record("original", "alias")
    return _create_kernel(record, manifest.grid(record), None, launch)


def test_offsets_do_not_shift_scalars_tied_bindings_or_output_alignment(tmp_path):
    def launch(image, entry, shared, grid, block, bindings, constants, export):
        assert constants == [0xFFFFFFFF, 0, 0x89ABCDEF, 0x12345678, 0, 0x3FC00000, 7, 1]
        source, target = bindings
        assert target.data_ptr() % 4096 == 0
        target.copy_(source)
        source.add_(1)

    kernel = _bind(
        tmp_path,
        launch,
        arguments=[
            {"scalar": "i32"},
            {"access": "readwrite", "shape": [None], "element": "i8"},
            {"scalar": "i64"},
            {"scalar": "f32"},
            {"scalar": "index"},
            {"access": "writeonly", "shape": [None], "element": "i8"},
        ],
        binding_alignments=[64, 4096],
        constant_count=8,
        offset_words=[1, 4],
    )
    options = {
        "workload": [],
        "argument_dims": [4],
        "result_shapes": [[4], [4]],
        "result_dtypes": [torch.uint8, torch.uint8],
        "tied_operands": [1, -1],
    }
    storage = torch.arange(5, dtype=torch.uint8)
    scalars = (0x1234567889ABCDEF, 1.5, (1 << 32) + 7)
    with pytest.raises(
        NotImplementedError, match="CPU export original::alias:.*alignment 64"
    ):
        kernel(-1, storage[1:], *scalars, **options)
    torch.testing.assert_close(storage, torch.arange(5, dtype=torch.uint8))
    source = storage[:4]
    tied, out = kernel(-1, source, *scalars, **options)
    assert tied is source
    torch.testing.assert_close(out, torch.arange(4, dtype=torch.uint8))
    torch.testing.assert_close(tied, out + 1)


def test_scalar_only_dispatch_and_empty_grid(tmp_path):
    launches = []

    def launch(image, entry, shared, grid, block, bindings, constants, export):
        launches.append((grid, tuple(bindings), tuple(constants)))

    fields = {
        "arguments": [{"scalar": "i32"}],
        "binding_alignments": [],
        "constant_count": 1,
        "offset_words": [],
    }
    options = {
        "workload": [],
        "argument_dims": [],
        "result_shapes": [],
        "result_dtypes": [],
        "tied_operands": [],
    }
    for grid in ([1, 0, 1], [1, 1, 0], [(1 << 32) - 1, 1, 1]):
        kernel = _bind(tmp_path, launch, grid=grid, **fields)
        assert kernel(-2, **options) == ()
    assert launches == [(((1 << 32) - 1, 1, 1), (), (0xFFFFFFFE,))]
    for arg in (torch.tensor(2), 2.5, 1 << 32, -(1 << 31) - 1):
        with pytest.raises(NotImplementedError, match="i32 scalar"):
            kernel(arg, **options)


def _compile_mixed(tmp_path, **target):
    class Model(torch.nn.Module):
        def forward(self, x, y, z):
            return torch.relu(x), -y, torch.abs(z)

    args = (torch.zeros(31), torch.zeros(57), torch.zeros(8))
    shapes = ({0: torch.export.Dim("x_size")}, {0: torch.export.Dim("y_size")}, None)
    graph = torch.export.export(Model(), args, dynamic_shapes=shapes).graph_module
    compiled = compile_iree_fx(graph, output_dir=tmp_path, **target)
    assert compiled.vmfb_path.stat().st_size
    return compiled


def _launch_files(compiled, directory, backend):
    manifest_path = compiled.kernel_manifest
    exports = json.loads(manifest_path.read_text())
    records = [record for group in exports.values() for record in group.values()]
    grids = [record["grid"] for record in records if isinstance(record["grid"], dict)]
    assert len(grids) >= 2 and len(grids) < len(records)
    assert {grid["file"] for grid in grids} == {"grid.bc"}
    assert len({grid["entry"] for grid in grids}) == len(grids)
    shutil.copy(manifest_path, directory)
    for file in {record["file"] for record in records} | {"grid.bc"}:
        shutil.copy(compiled.artifact_dir / file, directory)
    manifest = _KernelManifest(directory, backend)
    for executable, group in exports.items():
        for export, record in group.items():
            if isinstance(record["grid"], dict):
                assert record["grid"]["workload_count"] == 1
                description = manifest.record(executable, export)
                grid = manifest.grid(description)
                assert 0 in grid([0])
                assert grid([1]) == (1, 1, 1)
                assert all(grid([1 << 32]))
                for workload in ([], [1, 2], [1.5], [1 << 63], [-(1 << 63) - 1]):
                    with pytest.raises(ValueError, match="workload") as error:
                        grid(workload)
                    assert f"{executable}::{export}" in str(error.value)
    return manifest


def test_grid_bitcode_errors_and_callable_lifetime(tmp_path):
    grid = {"file": "grid.bc", "entry": "missing_grid", "workload_count": 1}
    _write_manifest(tmp_path, _record() | {"grid": grid})
    manifest = _KernelManifest(tmp_path, "cpu")
    record = manifest.record("original", "alias")
    path = tmp_path / "grid.bc"
    path.write_bytes(b"not bitcode")
    with pytest.raises(RuntimeError, match="original::alias:.*grid.bc.*missing_grid"):
        manifest.grid(record)
    compiled = _compile_mixed(tmp_path / "compiled")
    shutil.copy(compiled.artifact_dir / "grid.bc", path)
    with pytest.raises(RuntimeError, match="original::alias:.*grid.bc.*missing_grid"):
        create_cpu_kernel("original", "alias", artifact_dir=tmp_path, manifest=manifest)
    exports = json.loads(compiled.kernel_manifest.read_text())
    grid = next(
        item["grid"]
        for group in exports.values()
        for item in group.values()
        if isinstance(item["grid"], dict)
    )
    _write_manifest(tmp_path, _record() | {"grid": grid})
    manifest = _KernelManifest(tmp_path, "cpu")
    function = manifest.grid(manifest.record("original", "alias"))
    del manifest
    path.unlink()
    assert function([1]) == (1, 1, 1)


def test_mixed_cpu_exports_execute_without_phase_or_runtime_reads(tmp_path):
    compiled = _compile_mixed(tmp_path)
    directory = tmp_path / "launch"
    directory.mkdir()
    manifest = _launch_files(compiled, directory, "cpu")
    for node in compiled.graph.graph.nodes:
        if isinstance(node.target, IreeKernel):
            node.target = create_cpu_kernel(
                node.target.executable,
                node.target.export,
                artifact_dir=directory,
                manifest=manifest,
            )
    compiled.graph.recompile()
    shutil.rmtree(directory)
    for size in (0, 1, 63, 64, 65, 4097):
        x = torch.linspace(-2, 2, size)
        y = torch.linspace(-3, 3, 4097 - size)
        z = torch.arange(-4, 4, dtype=torch.float32)
        torch.testing.assert_close(compiled.graph(x, y, z), (x.relu(), -y, z.abs()))


@cuda_codegen_only
def test_cuda_dynamic_grids_execute_on_host(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    compiled = _compile_mixed(tmp_path, cuda_target="sm_80")
    _launch_files(compiled, tmp_path, "cuda")


@pytest.mark.rocm
@pytest.mark.skipif(
    not torch.version.hip and os.environ.get("KASHI_TEST_ROCM_COMPILER") != "1",
    reason="ROCm-enabled embedded compiler required",
)
def test_hip_dynamic_grids_execute_on_host(tmp_path):
    compiled = _compile_mixed(tmp_path, rocm_target="gfx942")
    _launch_files(compiled, tmp_path, "hip")
