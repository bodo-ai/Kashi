"""CPU, CUDA, and HIP execution coverage for IREE sigmoid promotion."""

import pytest
import torch
from fx_test_utils import RecordExamples
from gpu_test_utils import skip_iree_gpu_on_macos
from kashi.importer import _promote_iree_op
from kashi.iree_backend import compile_iree_fx
from torch._subclasses.fake_tensor import FakeTensorMode


@pytest.mark.parametrize(
    "mode",
    [
        "native",
        pytest.param("cuda", marks=[pytest.mark.cuda, skip_iree_gpu_on_macos]),
        pytest.param("hip", marks=[pytest.mark.rocm, skip_iree_gpu_on_macos]),
    ],
    ids=["cpu", "h100", "mi300x"],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_iree_sigmoid_gate_matches_pytorch(tmp_path, dtype, mode):
    """The sigmoid must round to the input dtype before its consumer multiplies."""
    device = "cpu" if mode == "native" else "cuda"
    gate = torch.tensor(
        [0.65234375, -0.0927734375, 0.6875, -0.515625, 1.4765625],
        dtype=dtype,
        device=device,
    )
    value = torch.tensor(
        [-1.0078125, -0.11669921875, 0.05322265625, -0.02490234375, -0.416015625],
        dtype=dtype,
        device=device,
    )

    graph = torch.fx.Graph()
    gate_node = graph.placeholder("gate")
    value_node = graph.placeholder("value")
    sigmoid = graph.call_function(torch.ops.aten.sigmoid.default, (gate_node,))
    product = graph.call_function(torch.ops.aten.mul.Tensor, (sigmoid, value_node))
    graph.output(product)
    compiled = _compile_native(tmp_path, graph, (gate, value), mode=mode)
    tolerance = (
        {"rtol": 0, "atol": 0}
        if dtype == torch.float16
        else {"rtol": 1e-6, "atol": 1e-7}
    )
    for x, y in ((gate, value), (gate.flip(0), -value)):
        torch.testing.assert_close(compiled(x, y), torch.sigmoid(x) * y, **tolerance)


def _compile_native(tmp_path, graph, inputs, operations=None, *, mode="native"):
    """Compile an FX graph with optional explicit promotion for native execution."""
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    with FakeTensorMode() as fake_mode:
        RecordExamples(gm, "val").run(*(fake_mode.from_tensor(x) for x in inputs))
    if operations is not None:
        _promote_iree_op(gm.graph, operations)
        gm.recompile()
    compilation = compile_iree_fx(gm, output_dir=tmp_path)
    assert compilation.execution_mode == mode
    assert compilation.kernel_manifest is not None
    return compilation.graph


def test_selected_silu_promotion_matches_pytorch(tmp_path):
    """A caller can opt in another operation without changing the default set."""
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    graph.output(graph.call_function(torch.ops.aten.silu.default, (source,)))
    value = torch.tensor([0.65234375, -1.0, 2.0], dtype=torch.float16)

    compiled = _compile_native(tmp_path, graph, (value,), {torch.ops.aten.silu.default})
    actual = compiled(value)

    torch.testing.assert_close(actual, torch.nn.functional.silu(value), rtol=0, atol=0)


def test_selected_addmm_promotion_preserves_tensor_operands_and_keywords(tmp_path):
    """All low-precision tensor inputs and scalar options survive promotion."""
    graph = torch.fx.Graph()
    bias = graph.placeholder("bias")
    left = graph.placeholder("left")
    right = graph.placeholder("right")
    graph.output(
        graph.call_function(
            torch.ops.aten.addmm.default,
            (bias, left, right),
            {"beta": 2, "alpha": 3},
        )
    )
    inputs = (
        torch.ones((2, 2), dtype=torch.float16),
        torch.tensor([[1, 2], [3, 4]], dtype=torch.float16),
        torch.eye(2, dtype=torch.float16),
    )

    compiled = _compile_native(tmp_path, graph, inputs, {torch.ops.aten.addmm.default})
    actual = compiled(*inputs)

    torch.testing.assert_close(
        actual, torch.tensor([[5, 8], [11, 14]], dtype=torch.float16), rtol=0, atol=0
    )
