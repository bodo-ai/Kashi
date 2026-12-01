"""CPU execution coverage for the IREE importer's sigmoid promotion."""

import iree.compiler
import iree.runtime as rt
import pytest
import torch
from fx_test_utils import RecordExamples
from kashi.importer import _import_fx
from torch._subclasses.fake_tensor import FakeTensorMode


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_iree_sigmoid_gate_matches_pytorch_on_cpu(dtype):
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
    # The embedded VMVX target cannot lower FP16 arithmetic; use IREE's CPU
    # compiler and runtime so the promoted graph is still executed end to end.
    vmfb = iree.compiler.compile_str(
        str(imported.module),
        target_backends=["llvm-cpu"],
        input_type="torch",
        extra_args=["--iree-llvmcpu-target-cpu=generic"],
    )
    config = rt.Config("local-task")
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
