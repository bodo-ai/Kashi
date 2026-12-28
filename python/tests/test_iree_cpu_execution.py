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
@pytest.mark.usefixtures("isolated_dynamo")
def test_cpu_dynamic_graph_executes_compiled_segments(tmp_path, monkeypatch, mode):
    """Dynamic CPU tensors must execute IREE code rather than the FX driver alone."""
    from kashi import iree_cpu
    from kashi.iree_backend import compile_iree_fx

    if mode is None:
        monkeypatch.delenv("KASHI_IREE_EXECUTION", raising=False)
    else:
        monkeypatch.setenv("KASHI_IREE_EXECUTION", mode)
    torch._dynamo.reset()
    launch = iree_cpu._launch_cpu
    executions = 0

    def record_launch(*args):
        nonlocal executions
        launch(*args)
        executions += 1

    monkeypatch.setattr(iree_cpu, "_launch_cpu", record_launch)

    def backend(gm, example_inputs):
        compilation = compile_iree_fx(gm, output_dir=tmp_path)
        assert compilation.execution_mode == "native"
        assert compilation.kernel_manifest.is_file()
        assert not (compilation.artifact_dir / "module.vmfb").exists()
        return compilation.graph.forward

    def model(x):
        return torch.ops.aten.neg.default(torch.ops.aten.relu.default(x))

    compiled = torch.compile(model, backend=backend, dynamic=True, fullgraph=True)
    for offset, rows in enumerate((31, 31, 7, 400)):
        x = torch.linspace(-2, 2, rows * 13).reshape(rows, 13) + offset
        before = executions
        torch.testing.assert_close(compiled(x), model(x))
        assert executions > before


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.usefixtures("isolated_dynamo")
def test_cpu_matmul_matches_torch(tmp_path, dtype):
    """A tiled CPU dispatch must compute all of a matrix product."""
    from kashi.iree_backend import compile_iree_fx

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(a, b):
        return torch.ops.aten.mm.default(a, b)

    torch.manual_seed(42)
    a, b = torch.randn(31, 64, dtype=dtype), torch.randn(64, 48, dtype=dtype)
    actual = torch.compile(model, backend=backend, fullgraph=True)(a, b)
    torch.testing.assert_close(actual, model(a, b))


@pytest.mark.usefixtures("isolated_dynamo")
def test_cpu_custom_op_boundary_preserves_mutation(tmp_path):
    """A custom CPU mutation observes the preceding compiled segment's output."""
    from kashi.iree_backend import compile_iree_fx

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


@pytest.mark.usefixtures("isolated_dynamo")
def test_cpu_dense_internal_views_fuse_across_shape_changes(tmp_path):
    """Keep contiguous shape-only changes with arithmetic in one computation.

    Selecting a row, adding a length-one dimension, and regrouping consecutive
    elements do not require new storage here. Changing the runtime row count
    checks that those layout proofs do not specialize the compiled graph to
    the first input size.
    """
    from kashi.iree_backend import compile_iree_fx

    compilations = []

    def backend(gm, example_inputs):
        compiled = compile_iree_fx(gm, output_dir=tmp_path)
        compilations.append(compiled)
        return compiled.graph.forward

    def model(x, rows):
        columns = torch.ops.aten.select.int(rows, 0, 0)
        columns = torch.ops.aten.unsqueeze.default(columns, -1)
        features = torch.ops.aten.neg.default(x).view(-1, 2, 4).reshape(-1, 8)
        return columns + features

    compiled = torch.compile(model, backend=backend, dynamic=False, fullgraph=True)
    for n in (5, 9):
        x = torch.arange(n * 8, dtype=torch.float32).view(n, 8)
        rows = torch.arange(n * 3, dtype=torch.float32).view(3, n)
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_dynamic(rows, 1)
        torch.testing.assert_close(compiled(x, rows), model(x, rows))
    [compilation] = compilations
    driver = (compilation.artifact_dir / "driver.mlir").read_text()
    assert driver.count("call @segment_") == 1
    assert not any(
        f"torch.aten.{op}" in driver
        for op in ("view", "reshape", "select", "unsqueeze")
    )


@pytest.mark.parametrize("returns_view", [False, True], ids=["internal", "escaping"])
@pytest.mark.usefixtures("isolated_dynamo")
def test_cpu_view_keeps_alias_across_driver_write(tmp_path, returns_view):
    """A view must observe a later write through another handle to its storage.

    Moving the view into a compiled segment that returns an independent copy
    would make it miss the driver's write to base. The escaping case also
    returns both handles and checks that the caller can still observe sharing.
    """
    from kashi.iree_backend import compile_iree_fx

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(x, replacement):
        base = torch.ops.aten.neg.default(x)
        view = base.view(2, 4)
        torch.ops.kashi_iree_cpu_execution.write.default(base, replacement)
        result = view + 1
        return (result, base, view) if returns_view else result

    x = torch.arange(8, dtype=torch.float32)
    replacement = x + 20
    actual = torch.compile(model, backend=backend, fullgraph=True)(x, replacement)
    expected = replacement.view(2, 4) + 1
    if returns_view:
        actual, base, view = actual
        base[3] = 123
        assert view[0, 3].item() == 123
    torch.testing.assert_close(actual, expected)


@pytest.mark.usefixtures("isolated_dynamo")
def test_cpu_strided_select_stays_in_driver(tmp_path):
    """Selecting a matrix column leaves gaps; it is not a contiguous row.

    The [4,6] input has strides [6,1], so this result advances six elements
    between logical neighbors. A shape alone cannot describe that layout to
    the dense compiled interface; PyTorch must retain the selection.
    """
    from kashi.iree_backend import compile_iree_fx

    compilations = []

    def backend(gm, example_inputs):
        compiled = compile_iree_fx(gm, output_dir=tmp_path)
        compilations.append(compiled)
        return compiled.graph.forward

    def model(x):
        return torch.ops.aten.neg.default(torch.ops.aten.select.int(x, 1, 1))

    x = torch.arange(24, dtype=torch.float32).view(4, 6)
    torch.testing.assert_close(
        torch.compile(model, backend=backend, fullgraph=True)(x), model(x)
    )
    [compilation] = compilations
    driver = (compilation.artifact_dir / "driver.mlir").read_text()
    assert "torch.aten.select.int" in driver


@pytest.mark.parametrize("strided", [False, True], ids=["dense", "strided"])
@pytest.mark.usefixtures("isolated_dynamo")
def test_cpu_dtype_changes_preserve_rounding(tmp_path, strided):
    """Preserve the intentional loss of precision in a float32 -> bfloat16 cast.

    BF16 is 16-bit bfloat floating point, with fewer fraction bits than FP32.
    Converting back to float32 does not recover discarded bits, so replacing
    the pair with the input would change the later addition. Slicing every
    other column also checks the driver path for noncontiguous source data.
    """
    from kashi.iree_backend import compile_iree_fx

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(x):
        return x.to(torch.bfloat16).float() + 1.0

    x = torch.linspace(-3.1, 3.2, 80).reshape(10, 8)
    if strided:
        x = x[:, ::2]
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    torch.testing.assert_close(compiled(x), model(x), rtol=0, atol=0)


@pytest.mark.usefixtures("isolated_dynamo")
def test_cpu_accepts_noncontiguous_input(tmp_path):
    """Packing transposed CPU input must preserve its logical values and shape.

    Adjacent columns in this input are not adjacent in memory. Direct dispatch
    must repack that layout, not reinterpret the original storage as row-major.
    """
    from kashi.iree_backend import compile_iree_fx

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(x):
        return torch.ops.aten.relu.default(x)

    x = torch.linspace(-2, 2, 80).reshape(10, 8).t()
    actual = torch.compile(model, backend=backend, fullgraph=True)(x)
    torch.testing.assert_close(actual, model(x))


@pytest.mark.usefixtures("isolated_dynamo")
def test_cpu_runs_aligned_slice(tmp_path):
    """A mid-allocation view can run when its logical start is byte-aligned.

    Contiguity alone does not ensure the required 64-byte address alignment;
    the offset here is 16 float32 elements, not 16 bytes.
    """
    from kashi.iree_backend import compile_iree_fx

    def backend(gm, example_inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(x):
        return torch.ops.aten.relu.default(x)

    # Skipping 16 floats (64 bytes) keeps the view's address 64-byte aligned.
    x = torch.linspace(-2, 2, 4096 + 16)[16:]
    assert x.data_ptr() % 64 == 0
    actual = torch.compile(model, backend=backend, fullgraph=True)(x)
    torch.testing.assert_close(actual, model(x))


@pytest.mark.usefixtures("isolated_dynamo")
def test_cpu_output_survives_compilation_teardown(tmp_path):
    """Results remain usable after the compiled callable is released."""
    from kashi.iree_backend import compile_iree_fx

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


@pytest.mark.usefixtures("isolated_dynamo")
def test_cpu_fused_residual_rms_norm_is_one_dispatch(tmp_path):
    """A RMS norm and a rounded residual sum are merged into the same dispatch region."""
    from kashi.iree_backend import compile_iree_fx

    compilations = []

    def backend(gm, example_inputs):
        compiled = compile_iree_fx(gm, output_dir=tmp_path)
        compilations.append(compiled)
        return compiled.graph.forward

    def model(w, x, residual):
        s = x.float() + residual.float()
        resid = s.to(torch.bfloat16)
        var = s.pow(2).mean(-1, keepdim=True)
        normed = (s * torch.rsqrt(var + 1e-6) * (w.float() + 1)).to(torch.bfloat16)
        return resid, normed

    generator = torch.Generator().manual_seed(0)

    def random(*shape):
        return torch.randn(shape, generator=generator).to(torch.bfloat16)

    compiled = torch.compile(model, backend=backend, dynamic=False, fullgraph=True)
    w = random(5120)
    for n in (2, 1, 7, 128):
        x, residual = random(n, 5120), random(n, 5120)
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_dynamic(residual, 0)
        resid, normed = compiled(w, x, residual)
        expected_resid, expected_normed = model(w, x, residual)
        assert torch.equal(resid, expected_resid)
        torch.testing.assert_close(normed, expected_normed)
    dynamic_batch = compilations[0].artifact_dir
    driver = (dynamic_batch / "driver.mlir").read_text()
    assert driver.count("call @segment_") == 1
    flow = (dynamic_batch / "flow.mlir").read_text()
    assert flow.count("flow.executable private") == 1
