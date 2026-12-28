"""Direct CUDA launches honor IREE's lowered binding and scalar ABI."""

import json

import pytest
import torch
from gpu_test_utils import cuda_gpu_required
from kashi.iree_cuda import _ptx_image, create_cuda_kernel
from kashi.iree_dispatch import _metadata

_VALID_LAUNCH_ATTRS = "workgroup_size = [16 : index, 1 : index, 1 : index], "


def _write_ptx_artifacts(tmp_path, launch_attrs=_VALID_LAUNCH_ATTRS):
    """Write a linked PTX entry and matching Flow, Stream, and HAL metadata."""
    phases = tmp_path / "phases"
    phases.mkdir()
    (tmp_path / "flow.mlir").write_text("""
flow.executable private @example {
  flow.executable.export public @flow_fn as("entry") workgroups() -> (index, index, index) {}
  builtin.module { func.func @flow_fn() { return } }
}
""")
    (phases / "module.stream.mlir").write_text("""
stream.executable private @example {
  builtin.module { func.func @kashi_kernel_0() { return } }
}
""")
    (phases / "module.executable-targets.mlir").write_text(f"""
hal.executable private @example {{
  hal.executable.variant public @cuda_nvptx_fb target(#target) {{
    hal.executable.export public @kashi_kernel_0 ordinal(0) layout(#layout) count(%arg0: !hal.device) -> (index, index, index) {{
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    }} <{launch_attrs}subgroup_size = 32>
  }}
}}
""")
    (tmp_path / "kernel_0.ptx").write_text(".visible .entry linked_entry() { ret; }")
    (tmp_path / "kernel_manifest.json").write_text(
        json.dumps(
            {
                "example": {
                    "entry": {
                        "file": "kernel_0.ptx",
                        "entry": "linked_entry",
                        "stable": "kashi_kernel_0",
                    }
                }
            }
        )
    )


@pytest.mark.parametrize(
    ("launch_attrs", "error"),
    [
        (_VALID_LAUNCH_ATTRS, None),
        ("", "missing workgroup_size"),
        (
            "workgroup_size = [16 : index, 1 : index], ",
            "workgroup_size 16 : index, 1 : index",
        ),
    ],
    ids=["valid", "missing-block", "malformed-block"],
)
def test_linked_manifest_joins_original_flow_and_stable_phase_exports(
    tmp_path, launch_attrs, error
):
    """Resolve the linked PTX entry only with a valid block shape."""
    _write_ptx_artifacts(tmp_path, launch_attrs)
    if error is not None:
        with pytest.raises(NotImplementedError, match=error):
            _metadata(
                tmp_path, "example", "entry", image_loader=_ptx_image, backend="CUDA"
            )
        return
    metadata = _metadata(
        tmp_path, "example", "entry", image_loader=_ptx_image, backend="CUDA"
    )
    assert metadata[7] == (16, 1, 1)
    assert metadata[10] == "linked_entry"


@pytest.mark.parametrize(
    ("artifact", "original", "replacement", "error", "message"),
    [
        (
            "kernel_manifest.json",
            '"example"',
            '"other"',
            RuntimeError,
            "Missing linked CUDA kernel",
        ),
        (
            "flow.mlir",
            "private @example",
            "private @other",
            RuntimeError,
            "Missing flow.executable",
        ),
        (
            "flow.mlir",
            'as("entry")',
            'as("other")',
            RuntimeError,
            "Missing Flow export",
        ),
        (
            "flow.mlir",
            "func.func @flow_fn",
            "func.func @other",
            RuntimeError,
            "Missing function",
        ),
        ("flow.mlir", "{ return } }", "", ValueError, "Unterminated"),
        (
            "phases/module.stream.mlir",
            "@kashi_kernel_0()",
            "@kashi_kernel_0(%arg0: i64)",
            NotImplementedError,
            "stream function parameter type",
        ),
        (
            "phases/module.executable-targets.mlir",
            "public @kashi_kernel_0",
            "public @other",
            RuntimeError,
            "Missing HAL export/count",
        ),
        (
            "phases/module.executable-targets.mlir",
            f"<{_VALID_LAUNCH_ATTRS}subgroup_size = 32>",
            "",
            NotImplementedError,
            "missing workgroup launch attributes",
        ),
    ],
    ids=[
        "missing-manifest-entry",
        "missing-executable",
        "missing-flow-export",
        "missing-function",
        "truncated-ir",
        "invalid-stream-constant",
        "missing-hal-export",
        "missing-launch-attributes",
    ],
)
def test_cuda_kernel_rejects_malformed_compilation_artifacts(
    tmp_path, artifact, original, replacement, error, message
):
    """Reject mismatched phase artifacts before an entry can be launched."""
    _write_ptx_artifacts(tmp_path)
    path = tmp_path / artifact
    path.write_text(path.read_text().replace(original, replacement))
    with pytest.raises(error, match=message):
        create_cuda_kernel("example", "entry", artifact_dir=tmp_path)


@cuda_gpu_required
def test_direct_ptx_uses_independent_output_offset_and_current_stream(tmp_path):
    """Do not shift a separately allocated output by IREE's old buffer offset.

    The Stream IR below wraps both offset and element count in util.assume.int,
    which adds compiler promises without changing those values. Multiple
    byte-divisibility promises (multiples of 16 and 32) on the offset must not
    make it interchangeable with the element count, which still determines
    the output shape and GPU launch size. These are byte constraints because
    stream.binding.subspan addresses storage bytes, not float32 elements.
    """
    phases = tmp_path / "phases"
    phases.mkdir()
    (tmp_path / "kernel_manifest.json").write_text(
        json.dumps(
            {
                "example": {
                    "entry": {
                        "file": "kernel_0.ptx",
                        "entry": "linked_entry",
                        "stable": "kashi_kernel_0",
                    }
                }
            }
        )
    )
    (tmp_path / "flow.mlir").write_text("""
flow.executable private @example {
  flow.executable.export public @entry workgroups(%arg0: index) -> (index, index, index) {
  }
  builtin.module {
    func.func @entry(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<?xf32>>, %arg1: index, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?xf32>>) {
      return
    }
  }
}
""")
    (phases / "x.stream.mlir").write_text("""
stream.executable private @example {
  builtin.module {
    func.func @kashi_kernel_0(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
      %c0 = arith.constant 0 : index
      %c32_i64 = arith.constant 32 : i64
      %0 = arith.extui %arg2 : i32 to i64
      %1 = arith.extui %arg3 : i32 to i64
      %2 = arith.shli %1, %c32_i64 : i64
      %3 = arith.ori %0, %2 : i64
      %4 = arith.index_castui %3 : i64 to index
      %5 = arith.extui %arg4 : i32 to i64
      %6 = arith.extui %arg5 : i32 to i64
      %7 = arith.shli %6, %c32_i64 : i64
      %8 = arith.ori %5, %7 : i64
      %9 = arith.index_castui %8 : i64 to index
      %10:2 = util.assume.int
          %4[<udiv = 16>, <udiv = 32>],
          %9<umin = 0>
        : index, index
      %11 = iree_tensor_ext.dispatch.workload.ordinal %10#1, 0 : index
      %12 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<?xf32>>{%11}
      %13 = stream.binding.subspan %arg1[%10#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?xf32>>{%11}
      return
    }
  }
}
""")
    (phases / "x.executable-targets.mlir").write_text("""
#layout = #hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, None>]>
hal.executable private @example {
  hal.executable.variant public @cuda_nvptx_fb target(#target) {
    hal.executable.export public @kashi_kernel_0 ordinal(0) layout(#layout) count(%arg0: !hal.device, %arg1: index) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } <workgroup_size = [128 : index, 1 : index, 1 : index], subgroup_size = 32>
  }
}
""")
    (tmp_path / "kernel_0.ptx").write_text("""
.version 7.0
.target sm_70
.address_size 64
.visible .entry linked_entry(
  .param .u64 .ptr .global .align 16 input,
  .param .u64 .ptr .global .align 16 output,
  .param .b32 offset_lo,
  .param .b32 offset_hi,
  .param .b32 size_lo,
  .param .b32 size_hi
) .maxntid 128, 1, 1 {
  .reg .pred %p;
  .reg .b32 %r<4>;
  .reg .b64 %rd<8>;
  .reg .f32 %f<2>;
  ld.param.u64 %rd1, [input];
  ld.param.u64 %rd2, [output];
  ld.param.u32 %r1, [offset_lo];
  ld.param.u32 %r2, [offset_hi];
  ld.param.u32 %r3, [size_lo];
  mov.u32 %r0, %tid.x;
  setp.ge.u32 %p, %r0, %r3;
  @%p bra DONE;
  cvt.u64.u32 %rd3, %r1;
  cvt.u64.u32 %rd4, %r2;
  shl.b64 %rd4, %rd4, 32;
  or.b64 %rd3, %rd3, %rd4;
  mul.wide.u32 %rd5, %r0, 4;
  add.u64 %rd6, %rd1, %rd5;
  add.u64 %rd7, %rd2, %rd3;
  add.u64 %rd7, %rd7, %rd5;
  ld.global.f32 %f0, [%rd6];
  add.f32 %f1, %f0, %f0;
  st.global.f32 [%rd7], %f1;
DONE:
  ret;
}
""")
    kernel = create_cuda_kernel("example", "entry", artifact_dir=tmp_path)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.arange(16, device="cuda", dtype=torch.float32)
        result = kernel(
            x,
            16,
            workload=[16],
            argument_dims=[16],
            result_shapes=[[16]],
            result_dtypes=[torch.float32],
            tied_operands=[-1],
        )
        result = result + 1
    stream.synchronize()
    torch.testing.assert_close(
        result.cpu(), torch.arange(16, dtype=torch.float32) * 2 + 1
    )


@cuda_gpu_required
def test_direct_ptx_preserves_tied_operand_identity(tmp_path):
    """A tied result must update and return the original CUDA tensor."""
    phases = tmp_path / "phases"
    phases.mkdir()
    (tmp_path / "kernel_manifest.json").write_text(
        json.dumps(
            {
                "example": {
                    "entry": {
                        "file": "kernel_0.ptx",
                        "entry": "linked_entry",
                        "stable": "kashi_kernel_0",
                    }
                }
            }
        )
    )
    (tmp_path / "flow.mlir").write_text("""
flow.executable private @example {
  flow.executable.export public @entry workgroups() -> (index, index, index) {}
  builtin.module {
    func.func @entry(%arg0: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16xf32>>) {
      return
    }
  }
}
""")
    (phases / "x.stream.mlir").write_text("""
stream.executable private @example {
  builtin.module {
    func.func @kashi_kernel_0(%arg0: !stream.binding {stream.alignment = 64 : index}) {
      %c0 = arith.constant 0 : index
      %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16xf32>>
      return
    }
  }
}
""")
    (phases / "x.executable-targets.mlir").write_text("""
hal.executable private @example {
  hal.executable.variant public @cuda_nvptx_fb target(#target) {
    hal.executable.export public @kashi_kernel_0 ordinal(0) layout(#layout) count(%arg0: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } <workgroup_size = [16 : index, 1 : index, 1 : index], subgroup_size = 32>
  }
}
""")
    (tmp_path / "kernel_0.ptx").write_text("""
.version 7.0
.target sm_70
.address_size 64
.visible .entry linked_entry(.param .u64 .ptr .global .align 16 buffer)
.maxntid 16, 1, 1 {
  .reg .b32 %r;
  .reg .b64 %rd<3>;
  .reg .f32 %f;
  ld.param.u64 %rd0, [buffer];
  mov.u32 %r, %tid.x;
  mul.wide.u32 %rd1, %r, 4;
  add.u64 %rd2, %rd0, %rd1;
  ld.global.f32 %f, [%rd2];
  add.f32 %f, %f, %f;
  st.global.f32 [%rd2], %f;
  ret;
}
""")
    kernel = create_cuda_kernel("example", "entry", artifact_dir=tmp_path)
    x = torch.arange(16, device="cuda", dtype=torch.float32)
    result = kernel(
        x,
        workload=[],
        argument_dims=[],
        result_shapes=[[16]],
        result_dtypes=[torch.float32],
        tied_operands=[0],
    )
    assert result is x
    torch.testing.assert_close(x.cpu(), torch.arange(16, dtype=torch.float32) * 2)
