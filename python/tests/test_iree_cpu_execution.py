"""Exercise IREE-compiled CPU segments through both execution modes."""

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


@pytest.mark.parametrize(
    "mode", [None, "native", "iree"], ids=["default", "native", "iree"]
)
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


@pytest.mark.parametrize("mode", ["native", "iree"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_matmul_matches_torch(tmp_path, monkeypatch, mode, dtype):
    """A tiled CPU dispatch must compute all of a matrix product."""
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", mode)
    torch._dynamo.reset()

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(a, b):
        return torch.ops.aten.mm.default(a, b)

    torch.manual_seed(42)
    a, b = torch.randn(31, 64, dtype=dtype), torch.randn(64, 48, dtype=dtype)
    actual = torch.compile(model, backend=backend, fullgraph=True)(a, b)
    torch.testing.assert_close(actual, model(a, b))


@pytest.mark.parametrize("mode", ["native", "iree"])
def test_cpu_custom_op_boundary_preserves_mutation(tmp_path, monkeypatch, mode):
    """A custom CPU mutation observes the preceding compiled segment's output."""
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", mode)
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


@pytest.mark.parametrize("mode", ["native", "iree"])
@pytest.mark.parametrize("strided", [False, True], ids=["dense", "strided"])
def test_cpu_dtype_changes_preserve_rounding(tmp_path, monkeypatch, mode, strided):
    """Compiling through casts must preserve rounding and accept strided inputs."""
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", mode)
    torch._dynamo.reset()

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(x):
        return x.to(torch.bfloat16).float() + 1.0

    x = torch.linspace(-3.1, 3.2, 80).reshape(10, 8)
    if strided:
        x = x[:, ::2]
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    torch.testing.assert_close(compiled(x), model(x), rtol=0, atol=0)


def test_cpu_runtime_accepts_noncontiguous_input(tmp_path, monkeypatch):
    """The IREE bridge packs strided CPU input without changing its values."""
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", "iree")
    torch._dynamo.reset()

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(x):
        return torch.ops.aten.relu.default(x)

    x = torch.linspace(-2, 2, 80).reshape(10, 8).t()
    actual = torch.compile(model, backend=backend, fullgraph=True)(x)
    torch.testing.assert_close(actual, model(x))


def test_cpu_runtime_runs_aligned_slice(tmp_path, monkeypatch):
    """A view that starts mid-allocation still runs when its address is aligned."""
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", "iree")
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


def test_cpu_runtime_output_survives_compilation_teardown(tmp_path, monkeypatch):
    """Copied results remain usable after the VM and its device are released."""
    from kashi.iree_backend import compile_iree_fx

    monkeypatch.setenv("KASHI_IREE_EXECUTION", "iree")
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
