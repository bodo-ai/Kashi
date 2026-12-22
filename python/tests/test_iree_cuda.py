"""Direct CUDA launches honor IREE's lowered binding and scalar ABI."""

import json

import torch
from gpu_test_utils import cuda_gpu_required
from kashi.iree_cuda import create_cuda_kernel


def _write_manifest(directory, arguments, alignments, block, constants=0, offsets=()):
    record = {
        "file": "kernel_0.ptx",
        "entry": "linked_entry",
        "stable": "kashi_kernel_0",
        "arguments": arguments,
        "binding_alignments": alignments,
        "constant_count": constants,
        "offset_words": offsets,
        "workgroup_size": [block, 1, 1],
        "local_memory_bytes": 0,
        "grid": [1, 1, 1],
    }
    (directory / "kernel_manifest.json").write_text(
        json.dumps({"example": {"entry": record}})
    )


@cuda_gpu_required
def test_direct_ptx_uses_independent_output_offset_and_current_stream(tmp_path):
    """An offset inserted by stream allocation must not shift a new output buffer."""
    _write_manifest(
        tmp_path,
        [
            {"access": "readonly", "shape": [None], "element": "f32"},
            {"scalar": "index"},
            {"access": "writeonly", "shape": [None], "element": "f32"},
        ],
        [64, 64],
        block=128,
        constants=4,
        offsets=[0, 1],
    )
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
    _write_manifest(
        tmp_path,
        [{"access": "readwrite", "shape": [16], "element": "f32"}],
        [64],
        block=16,
    )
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
