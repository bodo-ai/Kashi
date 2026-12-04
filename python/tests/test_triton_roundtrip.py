"""Preserve mutating Triton launches through FX and IREE compilation."""

import pytest
import torch
from fx_test_utils import META_KEYS, round_trip

triton = pytest.importorskip("triton")
import triton.language as tl


@triton.jit
def _add_one(input_ptr, output_ptr, count, BLOCK: tl.constexpr):
    """Write one output element per program, bounded by the input length."""
    index = tl.program_id(0)
    value = tl.load(input_ptr + index, mask=index < count, other=0)
    tl.store(output_ptr + index, value + 1, mask=index < count)


@pytest.mark.skipif(
    not triton.knobs.runtime.interpret, reason="Triton interpreter required"
)
@pytest.mark.parametrize("meta_key", META_KEYS)
def test_cpu_triton_round_trip_preserves_mutation_and_dynamic_grid(meta_key):
    """Replay a real HOP and consume its writes with different runtime sizes."""
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

    kernel_idx = kernel_side_table.add_kernel(_add_one)
    constant_args_idx = kernel_side_table.add_constant_args({"BLOCK": 32})

    # Dynamo cannot trace the Triton interpreter, so build the HOP it would
    # normally emit. Both the launch grid and the masked count are dynamic.
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    output = graph.placeholder("output")
    valid = graph.placeholder("valid")
    grid_size = graph.call_function(torch.ops.aten.sym_size.int, (x, 0))
    count = graph.call_function(torch.ops.aten.sym_size.int, (valid, 0))
    graph.call_function(
        torch.ops.higher_order.triton_kernel_wrapper_mutation,
        kwargs={
            "kernel_idx": kernel_idx,
            "constant_args_idx": constant_args_idx,
            "grid": [(grid_size, 1, 1)],
            "tma_descriptor_metadata": {},
            "kwargs": {"input_ptr": x, "output_ptr": output, "count": count},
        },
    )
    result = graph.call_function(torch.sigmoid, (output,))
    graph.output((output, result))

    _, rebuilt = round_trip(
        graph,
        torch.zeros(47),
        torch.full((47,), -4.0),
        torch.zeros(35),
        meta_key=meta_key,
    )
    for size, valid_count in ((47, 35), (85, 70)):
        x_value = torch.linspace(-2, 2, size)
        destination = torch.full_like(x_value, -4.0)
        expected = destination.clone()
        expected[:valid_count] = x_value[:valid_count] + 1

        written, actual = rebuilt(x_value, destination, torch.zeros(valid_count))

        assert written is destination
        torch.testing.assert_close(destination, expected)
        torch.testing.assert_close(actual, torch.sigmoid(expected))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("mode", ["fx", "hip" if torch.version.hip else "cuda", "iree"])
def test_triton_launch_preserves_mutation_and_dynamic_grid(tmp_path, monkeypatch, mode):
    """A later compiled operation must consume the values written by Triton."""
    from kashi.backend import compile_fx
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv(
        "KASHI_IREE_EXECUTION",
        mode if mode != "fx" else ("hip" if torch.version.hip else "cuda"),
    )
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
