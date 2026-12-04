"""CPU, CUDA, and HIP execution coverage for IREE sigmoid promotion."""

import iree.compiler
import iree.runtime as rt
import pytest
import torch
from fx_test_utils import RecordExamples
from gpu_test_utils import skip_iree_gpu_on_macos
from kashi.importer import _import_fx
from torch._subclasses.fake_tensor import FakeTensorMode


@pytest.mark.parametrize(
    ("driver", "backend", "target"),
    [
        ("local-task", "llvm-cpu", "--iree-llvmcpu-target-cpu=generic"),
        pytest.param(
            "cuda",
            "cuda",
            "--iree-cuda-target=sm_80",
            marks=[pytest.mark.cuda, skip_iree_gpu_on_macos],
        ),
        pytest.param(
            "hip",
            "rocm",
            "--iree-rocm-target=gfx942",
            marks=[pytest.mark.rocm, skip_iree_gpu_on_macos],
        ),
    ],
    ids=["cpu", "h100", "mi300x"],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_iree_sigmoid_gate_matches_pytorch(dtype, driver, backend, target):
    """The sigmoid must round to the input dtype before its consumer multiplies."""
    # The first pair differs by one FP16 step when IREE computes sigmoid in FP16.
    gate = torch.tensor(
        [0.65234375, -0.0927734375, 0.6875, -0.515625, 1.4765625],
        dtype=dtype,
    )
    value = torch.tensor(
        [-1.0078125, -0.11669921875, 0.05322265625, -0.02490234375, -0.416015625],
        dtype=dtype,
    )

    graph = torch.fx.Graph()
    gate_node = graph.placeholder("gate")
    value_node = graph.placeholder("value")
    sigmoid = graph.call_function(torch.ops.aten.sigmoid.default, (gate_node,))
    product = graph.call_function(torch.ops.aten.mul.Tensor, (sigmoid, value_node))
    graph.output(product)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    with FakeTensorMode() as mode:
        RecordExamples(gm).run(mode.from_tensor(gate), mode.from_tensor(value))

    imported = _import_fx(gm, promote_iree_sigmoid=True)
    # Use IREE's compiler and runtime to execute the imported graph end to end.
    vmfb = iree.compiler.compile_str(
        str(imported.module),
        target_backends=[backend],
        input_type="torch",
        extra_args=[target],
    )
    config = rt.Config(driver)
    module = rt.VmModule.from_flatbuffer(config.vm_instance, vmfb, warn_if_copy=False)
    bound = rt.load_vm_module(module, config=config)
    actual = torch.from_numpy(
        bound["main"](gate.numpy(), value.numpy()).to_host().copy()
    )

    expected = torch.sigmoid(gate) * value
    tolerance = (
        {"rtol": 0, "atol": 0}
        if dtype == torch.float16
        else {"rtol": 1e-6, "atol": 1e-7}
    )
    torch.testing.assert_close(actual, expected, **tolerance)


def _run_promoted_iree_cpu(graph, inputs, operations):
    """Compile an explicitly promoted FX graph with the real IREE CPU backend."""
    from kashi import importer

    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    with FakeTensorMode() as mode:
        RecordExamples(gm, "val").run(*(mode.from_tensor(value) for value in inputs))
    importer._promote_iree_op(gm.graph, operations)
    gm.recompile()
    imported = _import_fx(gm)
    vmfb = iree.compiler.compile_str(
        str(imported.module),
        target_backends=["llvm-cpu"],
        input_type="torch",
        extra_args=["--iree-llvmcpu-target-cpu=generic"],
    )
    config = rt.Config("local-task")
    module = rt.VmModule.from_flatbuffer(config.vm_instance, vmfb, warn_if_copy=False)
    result = rt.load_vm_module(module, config=config)["main"](
        *(value.numpy() for value in inputs)
    )
    return torch.from_numpy(result.to_host().copy())


def test_selected_silu_promotion_matches_pytorch():
    """A caller can opt in another operation without changing the default set."""
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    graph.output(graph.call_function(torch.ops.aten.silu.default, (source,)))
    value = torch.tensor([0.65234375, -1.0, 2.0], dtype=torch.float16)

    actual = _run_promoted_iree_cpu(graph, (value,), {torch.ops.aten.silu.default})

    torch.testing.assert_close(actual, torch.nn.functional.silu(value), rtol=0, atol=0)


def test_selected_addmm_promotion_preserves_tensor_operands_and_keywords():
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

    actual = _run_promoted_iree_cpu(graph, inputs, {torch.ops.aten.addmm.default})

    torch.testing.assert_close(
        actual, torch.tensor([[5, 8], [11, 14]], dtype=torch.float16), rtol=0, atol=0
    )
