"""Preserve mutating Triton launches through FX and IREE compilation."""

import pytest
import torch

triton = pytest.importorskip("triton")
import triton.language as tl


@triton.jit
def _add_one(input_ptr, output_ptr, count, BLOCK: tl.constexpr):
    """Write one output element per program, bounded by the input length."""
    index = tl.program_id(0)
    value = tl.load(input_ptr + index, mask=index < count, other=0)
    tl.store(output_ptr + index, value + 1, mask=index < count)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("mode", ["fx", "cuda", "iree"])
def test_triton_launch_preserves_mutation_and_dynamic_grid(tmp_path, monkeypatch, mode):
    """A later compiled operation must consume the values written by Triton."""
    from kashi.backend import compile_fx
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", mode if mode != "fx" else "cuda")
    torch._dynamo.reset()

    def backend(gm, inputs):
        if mode == "fx":
            return compile_fx(gm, inputs)
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(x):
        output = torch.empty_like(x)
        _add_one[(x.numel(),)](x, output, x.numel(), BLOCK=32)
        return torch.sigmoid(output)

    compiled = torch.compile(model, backend=backend, dynamic=True, fullgraph=True)
    for size in (47, 85):
        x = torch.linspace(-2, 2, size, device="cuda", dtype=torch.float32)
        torch.testing.assert_close(compiled(x), torch.sigmoid(x + 1))
