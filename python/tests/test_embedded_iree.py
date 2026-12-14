"""Exercise the private compiler without a compiler executable or CUDA device."""

import os
from pathlib import Path

import pytest
import torch
from iree.compiler import ir
from kashi import _native


def test_parse_error_does_not_poison_next_invocation(tmp_path):
    """A failed parse leaves the next compiler invocation usable."""
    bad = tmp_path / "bad"
    bad.mkdir()
    with pytest.raises(RuntimeError, match="parse"):
        _native.compile_iree("module { invalid", str(bad), target="vmvx")
    assert "error" in (bad / "iree-compile.log").read_text()

    good = tmp_path / "good"
    good.mkdir()
    _native.compile_iree(
        """module {
          func.func @main(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
            %y = torch.aten.relu %x : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
            return %y : !torch.vtensor<[4],f32>
          }
        }""",
        str(good),
        target="vmvx",
    )
    assert "func.func @main" in (good / "driver.mlir").read_text()
    assert (good / "flow.mlir").is_file()


def test_rocm_driver_only_graph_requires_no_gpu_or_target(tmp_path):
    """Driver-only ROCm graphs need neither a GPU nor ROCm code generation."""
    _native.compile_iree(
        "module { func.func @main() { return } }", str(tmp_path), target="rocm"
    )
    assert (tmp_path / "driver.mlir").is_file()
    assert not (tmp_path / "module.vmfb").exists()


@pytest.mark.skipif(
    not torch.version.hip and os.environ.get("KASHI_TEST_ROCM_COMPILER") != "1",
    reason="ROCm-enabled embedded compiler required",
)
def test_rocm_compiler_emits_hsaco_without_system_rocm(tmp_path, monkeypatch):
    """The embedded ROCm compiler must find its packaged device bitcode."""
    from iree.compiler.tools.binaries import find_tool

    # The private C++ entry point has no Python backend to expose IREE's linker.
    monkeypatch.setenv(
        "PATH", str(Path(find_tool("iree-lld")).parent), prepend=os.pathsep
    )
    _native.compile_iree(
        """module {
          func.func @main(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
            %y = torch.aten.relu %x : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
            return %y : !torch.vtensor<[4],f32>
          }
        }""",
        str(tmp_path),
        target="rocm",
        rocm_target="gfx942",
    )
    assert (tmp_path / "module.vmfb").is_file()
    assert list(tmp_path.glob("kernel_*.hsaco"))


def test_partition_preserves_resource_payload_and_source_location(tmp_path):
    """Both partition artifacts retain resource bytes and source locations."""
    assembly = """
module {
  func.func @main() -> !torch.vtensor<[4],f32> {
    %x = torch.vtensor.literal(dense_resource<weights> : tensor<4xf32>) : !torch.vtensor<[4],f32> loc("fixture.py":7:3)
    %y = torch.aten.relu %x : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    return %y : !torch.vtensor<[4],f32>
  }
}
{-#
  dialect_resources: { builtin: { weights: "0x040000000000803f000080bf00000040000000c0" } }
#-}
"""
    _native.compile_iree(assembly, str(tmp_path), target="vmvx")
    for artifact in ("partitioned.mlir", "driver.mlir"):
        text = (tmp_path / artifact).read_text()
        module = ir.Module.parse(text, ir.Context())
        assert module.operation.verify()
        assert 'loc("fixture.py":7:3)' in text
        assert "0x040000000000803f000080bf00000040000000c0" in text.lower()


@pytest.mark.parametrize("chain", [False, True], ids=["identity", "chain-and-slice"])
def test_native_compiler_eliminates_redundant_resizes_on_cpu(tmp_path, chain):
    import iree.runtime as rt

    assembly = """module {
      func.func @main() -> !torch.vtensor<[4],f32> {
        %x = torch.vtensor.literal(dense<[1.0, -2.0, 3.0, -4.0]> : tensor<4xf32>) : !torch.vtensor<[4],f32>
        %zero = torch.constant.int 0
        %one = torch.constant.int 1
        %two = torch.constant.int 2
        %four = torch.constant.int 4
        %shape = torch.prim.ListConstruct %four : (!torch.int) -> !torch.list<int>
        %view = torch.aten.view %x, %shape : !torch.vtensor<[4],f32>, !torch.list<int> -> !torch.vtensor<[4],f32>
        %matrix = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
        %reshape = torch.aten.reshape %view, %matrix : !torch.vtensor<[4],f32>, !torch.list<int> -> !torch.vtensor<[2,2],f32>
        %flat = torch.aten.view %reshape, %shape : !torch.vtensor<[2,2],f32>, !torch.list<int> -> !torch.vtensor<[4],f32>
        %slice = torch.aten.slice.Tensor %flat, %zero, %zero, %four, %one : !torch.vtensor<[4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4],f32>
        %out = torch.aten.neg %slice : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
        return %out : !torch.vtensor<[4],f32>
      }
    }"""
    if not chain:
        start = assembly.index("        %matrix =")
        end = assembly.index("        %out =")
        assembly = (assembly[:start] + assembly[end:]).replace(
            "torch.aten.neg %slice", "torch.aten.neg %view"
        )
    _native.compile_iree(assembly, str(tmp_path), target="vmvx")
    artifacts = "\n".join(
        (tmp_path / artifact).read_text()
        for artifact in ("partitioned.mlir", "driver.mlir")
    )
    assert artifacts.count("torch.aten.view") == int(chain)
    assert "torch.aten.reshape" not in artifacts
    assert "torch.aten.slice.Tensor" not in artifacts
    if chain:
        # The surviving view runs in the driver, not the compiled segment.
        return

    config = rt.Config("local-task")
    module = rt.VmModule.copy_buffer(
        config.vm_instance, (tmp_path / "module.vmfb").read_bytes()
    )
    actual = rt.load_vm_module(module, config=config)["segment_0"]()
    torch.testing.assert_close(
        torch.from_numpy(actual.to_host()), torch.tensor([-1.0, 2.0, -3.0, 4.0])
    )
