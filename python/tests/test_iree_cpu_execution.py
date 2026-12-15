"""Exercise IREE-compiled CPU segments through the native workgroup ABI."""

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


@pytest.mark.parametrize("mode", [None, "native"], ids=["default", "native"])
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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_matmul_matches_torch(tmp_path, dtype):
    """A tiled CPU dispatch must compute all of a matrix product."""
    from kashi.iree_backend import compile_iree_fx

    torch._dynamo.reset()

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(a, b):
        return torch.ops.aten.mm.default(a, b)

    torch.manual_seed(42)
    a, b = torch.randn(31, 64, dtype=dtype), torch.randn(64, 48, dtype=dtype)
    actual = torch.compile(model, backend=backend, fullgraph=True)(a, b)
    torch.testing.assert_close(actual, model(a, b))


def test_cpu_custom_op_boundary_preserves_mutation(tmp_path):
    """A custom CPU mutation observes the preceding compiled segment's output."""
    from kashi.iree_backend import compile_iree_fx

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


def test_cpu_runs_aligned_slice(tmp_path):
    """A view that starts mid-allocation still runs when its address is aligned."""
    from kashi.iree_backend import compile_iree_fx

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


def test_cpu_output_survives_compilation_teardown(tmp_path):
    """Results remain usable after the compiled callable is released."""
    from kashi.iree_backend import compile_iree_fx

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


def test_cpu_executes_constant_masks_without_vm_initialization(tmp_path):
    """Direct dispatch must rebuild shared constant expressions without a VM."""
    from kashi.iree_backend import compile_iree_fx

    class Model(torch.nn.Module):
        def forward(self, x, y):
            lanes = torch.arange(32, device=x.device)
            q = torch.bitwise_and(lanes % 3 == 1, lanes < 33)
            k = torch.bitwise_and(lanes % 3 == 2, lanes < 30)
            return torch.where(q, x, y), torch.where(k, x, y), q, k

    model = Model()
    x = torch.arange(32, dtype=torch.bfloat16).unsqueeze(0)
    y = -x
    graph = torch.export.export(model, (x, y)).graph_module
    compiled = compile_iree_fx(graph, output_dir=tmp_path)
    torch.testing.assert_close(compiled.graph(x, y), model(x, y))


def test_cpu_segment_consumes_a_strided_slice(tmp_path):
    """A split projection slice is strided until it crosses the dense ABI."""
    from kashi.iree_backend import compile_iree_fx

    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.silu(x[:, :32]) * x[:, 32:]

    model = Model()
    x = torch.linspace(-1, 1, 192, dtype=torch.bfloat16).reshape(3, 64)
    rows = torch.export.Dim("rows")
    graph = torch.export.export(model, (x,), dynamic_shapes=({0: rows},)).graph_module
    compiled = compile_iree_fx(graph, output_dir=tmp_path)
    torch.testing.assert_close(compiled.graph(x), (model(x),))
