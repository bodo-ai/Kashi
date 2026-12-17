import pytest
import torch
from fx_test_utils import META_KEYS, RecordExamples, compile_graph
from kashi import triton as kashi_triton
from kashi.importer import import_fx
from kashi.iree_backend import compile_iree_fx
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

triton = pytest.importorskip("triton")
import triton.language as tl


@triton.jit
def _add_one(input_ptr, output_ptr, count, BLOCK: tl.constexpr):
    index = tl.program_id(0)
    value = tl.load(input_ptr + index, mask=index < count, other=0)
    tl.store(output_ptr + index, value + 1, mask=index < count)


requires_interpreter = pytest.mark.skipif(
    not triton.knobs.runtime.interpret, reason="Triton interpreter required"
)


def _add_one_launch(graph, source, destination, count):
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

    grid_size = graph.call_function(torch.ops.aten.sym_size.int, (source, 0))
    graph.call_function(
        torch.ops.higher_order.triton_kernel_wrapper_mutation,
        kwargs={
            "kernel_idx": kernel_side_table.add_kernel(_add_one),
            "constant_args_idx": kernel_side_table.add_constant_args({"BLOCK": 32}),
            "grid": [(grid_size, 1, 1)],
            "tma_descriptor_metadata": {},
            "kwargs": {
                "input_ptr": source,
                "output_ptr": destination,
                "count": count,
            },
        },
    )


@requires_interpreter
@pytest.mark.parametrize("meta_key", META_KEYS)
def test_cpu_triton_preserves_mutation_and_dynamic_grid(tmp_path, meta_key):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    output = graph.placeholder("output")
    valid = graph.placeholder("valid")
    count = graph.call_function(torch.ops.aten.sym_size.int, (valid, 0))
    _add_one_launch(graph, x, output, count)
    result = graph.call_function(torch.ops.aten.sigmoid.default, (output,))
    graph.output((output, result))

    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    inputs = [torch.zeros(size) for size in (47, 47, 35)]
    with FakeTensorMode(shape_env=ShapeEnv()) as mode:
        RecordExamples(gm, meta_key).run(*(mode.from_tensor(x) for x in inputs))
    mlir = str(import_fx(gm))
    assert '"torch.kashi.triton_launch"' in mlir
    assert "triton_launch_functional" not in mlir

    compiled = compile_iree_fx(gm, output_dir=tmp_path).graph
    for size, valid_count in ((47, 35), (85, 70)):
        x_value = torch.linspace(-2, 2, size)
        destination = torch.full_like(x_value, -4.0)
        expected = destination.clone()
        expected[:valid_count] = x_value[:valid_count] + 1

        written, actual = compiled(x_value, destination, torch.zeros(valid_count))

        assert written is destination
        torch.testing.assert_close(destination, expected)
        torch.testing.assert_close(actual, torch.sigmoid(expected))


def _fresh_output_graph(*, alias_read=False):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    source = graph.call_function(torch.ops.aten.mul.Tensor, (x, 1))
    output = graph.call_function(torch.ops.aten.empty_like.default, (x,))
    if alias_read:
        view = graph.call_function(torch.ops.aten.view.default, (output, [-1]))
    count = graph.call_function(torch.ops.aten.sym_size.int, (x, 0))
    _add_one_launch(graph, source, output, count)
    result = graph.call_function(torch.ops.aten.sigmoid.default, (output,))
    graph.output((result, view) if alias_read else result)
    return graph


@requires_interpreter
@pytest.mark.parametrize("precise", [True, False])
def test_triton_launch_writing_fresh_buffer_is_functional(monkeypatch, precise):
    if precise:
        monkeypatch.setattr(kashi_triton, "_written_tensors", lambda node, _: [1])
    x = torch.linspace(-2, 2, 47)
    gm, compiled = compile_graph(_fresh_output_graph(), x)
    mlir = str(import_fx(gm))

    assert '"torch.kashi.triton_launch_functional"' in mlir
    assert '"torch.kashi.triton_launch"' not in mlir
    assert "-> ()" not in mlir
    assert "empty" not in mlir
    torch.testing.assert_close(compiled(x), torch.sigmoid(x + 1))


@requires_interpreter
def test_triton_launch_writing_operand_passed_twice_is_functional(monkeypatch):
    monkeypatch.setattr(kashi_triton, "_written_tensors", lambda node, _: [0])
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    data = graph.call_function(torch.ops.aten.mul.Tensor, (x, 1))
    count = graph.call_function(torch.ops.aten.sym_size.int, (x, 0))
    _add_one_launch(graph, data, data, count)
    graph.output(graph.call_function(torch.ops.aten.mul.Tensor, (data, 2)))

    x = torch.linspace(-2, 2, 47)
    gm, compiled = compile_graph(graph, x)
    assert '"torch.kashi.triton_launch_functional"' in str(import_fx(gm))
    torch.testing.assert_close(compiled(x), (x + 1) * 2)


def _buffer_graph(make_buffer):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    valid = graph.placeholder("valid")
    size = graph.call_function(torch.ops.aten.sym_size.int, (x, 0))
    count = graph.call_function(torch.ops.aten.sym_size.int, (valid, 0))
    output = make_buffer(graph, x, size)
    _add_one_launch(graph, x, output, count)
    graph.output(output)
    return graph


@requires_interpreter
def test_triton_launch_allocates_zeros_buffer(monkeypatch):
    monkeypatch.setattr(kashi_triton, "_written_tensors", lambda node, _: [1])

    def zeros(graph, x, size):
        return graph.call_function(
            torch.ops.aten.zeros.default, ([size],), {"dtype": torch.float32}
        )

    x, valid = torch.linspace(1, 2, 47), torch.zeros(20)
    gm, compiled = compile_graph(_buffer_graph(zeros), x, valid)
    assert "torch.aten.zeros" not in str(import_fx(gm))
    expected = torch.zeros_like(x)
    expected[:20] = x[:20] + 1
    torch.testing.assert_close(compiled(x, valid), expected)


@requires_interpreter
def test_triton_launch_allocates_buffer_made_like_another(monkeypatch):
    monkeypatch.setattr(kashi_triton, "_written_tensors", lambda node, _: [1])

    def like(graph, x, size):
        first = graph.call_function(
            torch.ops.aten.empty.memory_format, ([size],), {"dtype": torch.float32}
        )
        return graph.call_function(torch.ops.aten.empty_like.default, (first,))

    x, valid = torch.linspace(1, 2, 86), torch.zeros(43)
    gm, compiled = compile_graph(_buffer_graph(like), x, valid)
    assert "empty" not in str(import_fx(gm))
    actual = compiled(x, valid)
    assert actual.shape == x.shape
    torch.testing.assert_close(actual[:43], x[:43] + 1)


@requires_interpreter
def test_triton_launch_keeps_buffer_used_before_call(monkeypatch):
    monkeypatch.setattr(kashi_triton, "_written_tensors", lambda node, _: [1])

    def used(graph, x, size):
        buffer = graph.call_function(torch.ops.aten.empty_like.default, (x,))
        graph.call_function(torch.ops.aten.sym_size.int, (buffer, 0))
        return buffer

    x, valid = torch.linspace(1, 2, 86), torch.zeros(43)
    gm, compiled = compile_graph(_buffer_graph(used), x, valid)
    mlir = str(import_fx(gm))
    assert "torch.aten.empty_like" in mlir
    assert '"torch.kashi.triton_launch_functional"' in mlir
    torch.testing.assert_close(compiled(x, valid)[:43], x[:43] + 1)


@requires_interpreter
def test_triton_launch_with_alias_read_after_call_is_rejected(monkeypatch):
    monkeypatch.setattr(kashi_triton, "_written_tensors", lambda node, _: [1])
    gm = torch.fx.GraphModule(torch.nn.Module(), _fresh_output_graph(alias_read=True))
    with FakeTensorMode():
        RecordExamples(gm).run(torch.zeros(47))
    with pytest.raises(NotImplementedError, match="Triton launch.*alias"):
        import_fx(gm)


@(pytest.mark.rocm if torch.version.hip else pytest.mark.cuda)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU device required")
def test_triton_launch_preserves_mutation_and_dynamic_grid(tmp_path, monkeypatch):
    monkeypatch.setenv("KASHI_IREE_EXECUTION", "hip" if torch.version.hip else "cuda")
    torch._dynamo.reset()

    def backend(gm, inputs):
        return compile_iree_fx(gm, output_dir=tmp_path).graph.forward

    def model(x):
        output = torch.empty_like(x)
        _add_one[(x.numel(),)](x, output, x.numel(), BLOCK=32)
        return torch.sigmoid(output)

    compiled = torch.compile(model, backend=backend, dynamic=True, fullgraph=True)
    for size in (47, 85):
        x = torch.linspace(-2, 2, size, device="cuda", dtype=torch.float32)
        torch.testing.assert_close(compiled(x), torch.sigmoid(x + 1))


@requires_interpreter
def test_triton_launch_functional_runs_eagerly():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    output = graph.placeholder("output")
    _add_one_launch(
        graph, x, output, graph.call_function(torch.ops.aten.sym_size.int, (x, 0))
    )
    (launch,) = graph.find_nodes(
        op="call_function", target=torch.ops.higher_order.triton_kernel_wrapper_mutation
    )
    x_value, output_value = torch.arange(5.0), torch.zeros(5)
    x.meta["val"], output.meta["val"] = x_value, output_value
    for size in graph.find_nodes(
        op="call_function", target=torch.ops.aten.sym_size.int
    ):
        size.meta["val"] = 5
    tensors, integers, template = kashi_triton._encode_launch(launch)
    tensors = [node.meta["val"] for node in tensors]
    integers = [node.meta["val"] for node in integers]

    sizes, allocations = kashi_triton.encode_allocations(
        {1: ([5], torch.float32, torch.device("cpu"), True)}
    )

    copied, allocated = torch.ops.kashi.triton_launch_functional(
        tensors, integers, [], template, "[]", [1, 0]
    )
    (new,) = torch.ops.kashi.triton_launch_functional(
        tensors[:1], integers, sizes, template, allocations, [1]
    )

    torch.testing.assert_close(copied, x_value + 1)
    torch.testing.assert_close(new, x_value + 1)
    torch.testing.assert_close(allocated, x_value)
    torch.testing.assert_close(output_value, torch.zeros(5))
    with FakeTensorMode() as mode:
        fake = [mode.from_tensor(tensor) for tensor in tensors]
        (result,) = torch.ops.kashi.triton_launch_functional(
            fake[:1], integers, sizes, template, allocations, [1]
        )
    assert (result.shape, result.stride()) == (output_value.shape, (1,))
    with pytest.raises(ValueError, match="2 sizes"):
        kashi_triton.decode_allocations([5, 5], allocations)
