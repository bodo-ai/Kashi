"""Preserve mutating Triton launches through FX and IREE compilation."""

import operator

import pytest
import torch
from fx_test_utils import META_KEYS, RecordExamples, call_targets, round_trip
from kashi import triton as kashi_triton
from kashi.importer import import_fx
from kashi.mlir_to_fx import rebuild_fx
from torch._subclasses.fake_tensor import FakeTensorMode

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


requires_interpreter = pytest.mark.skipif(
    not triton.knobs.runtime.interpret, reason="Triton interpreter required"
)


def _add_one_launch(graph, source, destination, count):
    """Launch ``_add_one`` from ``source`` into ``destination`` over ``count``."""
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


def _import_graph(graph, *inputs):
    """Import a Triton HOP graph with fake examples, without running kernels."""
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    with FakeTensorMode() as mode:
        RecordExamples(gm).run(*(mode.from_tensor(value) for value in inputs))
    return import_fx(gm)


def _import(graph, *inputs):
    imported = _import_graph(graph, *inputs)
    return str(imported.module), rebuild_fx(imported.module, imported.out_spec)


def _fresh_output_graph(*, alias_read=False):
    """``sigmoid(x + 1)``, where a launch writes ``x + 1`` into a new buffer.
    With ``alias_read``, a view of the buffer made before the launch is also
    returned."""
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
    """The MLIR reads the launch's results, and the rebuilt graph writes the
    buffer in place again. Under the interpreter PyTorch cannot analyze the
    kernel, so every tensor counts as written unless ``precise`` says which."""
    if precise:
        monkeypatch.setattr(kashi_triton, "_written_tensors", lambda node, _: [1])
    mlir, rebuilt = _import(_fresh_output_graph(), torch.zeros(47))

    assert '"torch.kashi.triton_launch_functional"' in mlir
    assert '"torch.kashi.triton_launch"' not in mlir
    assert "-> ()" not in mlir
    # The functional op allocates the buffer.
    assert "empty" not in mlir
    assert call_targets(
        rebuilt,
        {
            torch.ops.kashi.triton_launch.default,
            torch.ops.kashi.triton_launch_functional.default,
            torch.ops.aten.clone.default,
            torch.ops.aten.empty.memory_format,
        },
    ) == [torch.ops.aten.empty.memory_format, torch.ops.kashi.triton_launch.default]
    for size in (47, 85):
        x = torch.linspace(-2, 2, size)
        torch.testing.assert_close(rebuilt(x), torch.sigmoid(x + 1))


@requires_interpreter
def test_triton_launch_writing_operand_passed_twice_is_functional(monkeypatch):
    """A tensor passed as both input and output is one written operand."""
    monkeypatch.setattr(kashi_triton, "_written_tensors", lambda node, _: [0])
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    data = graph.call_function(torch.ops.aten.mul.Tensor, (x, 1))
    count = graph.call_function(torch.ops.aten.sym_size.int, (x, 0))
    _add_one_launch(graph, data, data, count)
    graph.output(graph.call_function(torch.ops.aten.mul.Tensor, (data, 2)))

    mlir, rebuilt = _import(graph, torch.zeros(47))

    assert '"torch.kashi.triton_launch_functional"' in mlir
    x = torch.linspace(-2, 2, 47)
    torch.testing.assert_close(rebuilt(x), (x + 1) * 2)


@requires_interpreter
def test_triton_launch_writing_graph_input_is_unchanged():
    """The MLIR does not model writes to graph inputs; the launch stays."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    output = graph.placeholder("output")
    _add_one_launch(graph, x, output, 47)
    graph.output(output)

    mlir, _ = _import(graph, torch.zeros(47), torch.zeros(47))

    assert '"torch.kashi.triton_launch"' in mlir
    assert "triton_launch_functional" not in mlir


def _buffer_graph(make_buffer):
    """``x + 1`` written by a launch over the first ``valid.numel()`` elements
    into the buffer ``make_buffer(graph, x, size)`` returns, where ``size`` is
    ``x``'s."""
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
    """The part of a ``zeros`` buffer the kernel does not write stays zero."""
    monkeypatch.setattr(kashi_triton, "_written_tensors", lambda node, _: [1])

    def zeros(graph, x, size):
        return graph.call_function(
            torch.ops.aten.zeros.default, ([size],), {"dtype": torch.float32}
        )

    mlir, rebuilt = _import(_buffer_graph(zeros), torch.zeros(47), torch.zeros(20))

    assert "torch.aten.zeros" not in mlir
    for size, count in ((47, 20), (86, 43)):
        x = torch.linspace(1, 2, size)
        expected = torch.zeros(size)
        expected[:count] = x[:count] + 1
        torch.testing.assert_close(rebuilt(x, torch.zeros(count)), expected)


@requires_interpreter
def test_triton_launch_allocates_buffer_made_like_another(monkeypatch):
    """A buffer made like another allocation takes that allocation's size,
    and the other allocation, now unused, is removed."""
    monkeypatch.setattr(kashi_triton, "_written_tensors", lambda node, _: [1])

    def like(graph, x, size):
        first = graph.call_function(
            torch.ops.aten.empty.memory_format, ([size],), {"dtype": torch.float32}
        )
        return graph.call_function(torch.ops.aten.empty_like.default, (first,))

    mlir, rebuilt = _import(_buffer_graph(like), torch.zeros(47), torch.zeros(20))

    assert "empty" not in mlir
    assert call_targets(rebuilt, {torch.ops.aten.empty.memory_format}) == [
        torch.ops.aten.empty.memory_format
    ]
    x = torch.linspace(1, 2, 86)
    torch.testing.assert_close(rebuilt(x, torch.zeros(43))[:43], x[:43] + 1)


@requires_interpreter
def test_triton_launch_keeps_buffer_used_before_call(monkeypatch):
    """A buffer used before the launch stays an operand; its write is
    checked like any other."""
    monkeypatch.setattr(kashi_triton, "_written_tensors", lambda node, _: [1])

    def used(graph, x, size):
        buffer = graph.call_function(torch.ops.aten.empty_like.default, (x,))
        graph.call_function(torch.ops.aten.sym_size.int, (buffer, 0))
        return buffer

    mlir, rebuilt = _import(_buffer_graph(used), torch.zeros(47), torch.zeros(20))

    assert "torch.aten.empty_like" in mlir
    assert '"torch.kashi.triton_launch_functional"' in mlir
    x = torch.linspace(1, 2, 86)
    torch.testing.assert_close(rebuilt(x, torch.zeros(43))[:43], x[:43] + 1)


@requires_interpreter
def test_triton_launch_with_alias_read_after_call_is_rejected(monkeypatch):
    monkeypatch.setattr(kashi_triton, "_written_tensors", lambda node, _: [1])
    with pytest.raises(NotImplementedError, match="Triton launch.*alias"):
        _import(_fresh_output_graph(alias_read=True), torch.zeros(47))


def _split_launch_graph(split, sections, *, read="sibling", sibling_operand=False):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    weight = graph.placeholder("weight")
    base = graph.call_function(torch.ops.aten.linear.default, (x, weight))
    dim = -1
    if read == "overlapping origin":
        # The first element of the right piece is also in the left piece.
        base = graph.call_function(torch.ops.aten.unfold.default, (base, 1, 3, 1))
        dim, sections = 1, 1
    pieces = graph.call_function(split, (base, sections, dim))
    destination = graph.call_function(operator.getitem, (pieces, 1))
    if read == "base":
        other = base
    else:
        index = {"same piece": 1, "negative index": -1}.get(read, 0)
        other = graph.call_function(operator.getitem, (pieces, index))
    count = 3 if read == "stride gap" else 1
    _add_one_launch(
        graph, other if sibling_operand else destination, destination, count
    )
    written = graph.call_function(torch.ops.aten.neg.default, (destination,))
    observed = graph.call_function(torch.ops.aten.neg.default, (other,))
    graph.output((written, observed))
    return graph


@requires_interpreter
@pytest.mark.parametrize(
    ("split", "sections"),
    [
        (torch.ops.aten.split.Tensor, 2),
        (torch.ops.aten.split_with_sizes.default, [2, 2]),
    ],
)
@pytest.mark.parametrize("sibling_operand", [False, True])
def test_triton_launch_with_disjoint_split_sibling_read(
    monkeypatch, split, sections, sibling_operand
):
    if sibling_operand:
        # The interpreter cannot analyze the kernel to identify its one write.
        monkeypatch.setattr(kashi_triton, "_written_tensors", lambda node, _: [1])
    graph = _split_launch_graph(split, sections, sibling_operand=sibling_operand)
    x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    weight = torch.eye(4)
    eager = torch.fx.GraphModule(torch.nn.Module(), graph)

    _, rebuilt = _import(graph, x, weight)
    expected = x[:, 2:].clone()
    expected[0, 0] = x[0, 0 if sibling_operand else 2] + 1
    eager_result = eager(x, weight)
    torch.testing.assert_close(eager_result, (-expected, -x[:, :2]))
    torch.testing.assert_close(rebuilt(x, weight), eager_result)


@requires_interpreter
@pytest.mark.parametrize(
    "read",
    [
        "same piece",
        "negative index",
        "base",
        "overlapping origin",
        "stride gap",
    ],
)
def test_triton_launch_preserves_split_alias_reads(read):
    graph = _split_launch_graph(torch.ops.aten.split.Tensor, 2, read=read)
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    weight = torch.eye(4)
    eager = torch.fx.GraphModule(torch.nn.Module(), graph)

    _, rebuilt = _import(graph, x, weight)

    expected = eager(x, weight)
    if read == "stride gap":
        # The flat pointer store reaches the next row of the left piece.
        assert expected[1][1, 0].item() == -5
    torch.testing.assert_close(rebuilt(x, weight), expected)


@requires_interpreter
def test_partitioned_triton_launch_preserves_split_stride_gap(tmp_path):
    """Compiled producers and consumers must observe the driver's split write."""
    from iree.compiler import ir
    from kashi import _native
    from kashi.iree_reassembly import _segment_functions

    runtime = pytest.importorskip("iree.runtime")
    graph = _split_launch_graph(torch.ops.aten.split.Tensor, 2, read="stride gap")
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    weight = torch.eye(4)
    imported = _import_graph(graph, x, weight)
    _native.compile_iree(str(imported.module), str(tmp_path), target="vmvx")

    module = runtime.load_vm_flatbuffer_file(
        str(tmp_path / "module.vmfb"), driver="local-task"
    )
    with ir.Context():
        driver = ir.Module.parse((tmp_path / "driver.mlir").read_text())
        segments = ir.Module.parse((tmp_path / "partitioned.mlir").read_text())

    def handle(name, arity):
        segment = module[name]

        def invoke(*args):
            outputs = segment(*(value.contiguous().numpy() for value in args))
            outputs = (outputs,) if arity == 1 else outputs
            # The driver will mutate the linear result through a split view.
            return tuple(torch.from_numpy(value.to_host().copy()) for value in outputs)

        def splice(graph, args):
            call = graph.call_function(invoke, tuple(args))
            return [
                graph.call_function(operator.getitem, (call, i)) for i in range(arity)
            ]

        return splice

    handlers = {
        name: handle(name, len(function.type.results))
        for name, function in _segment_functions(segments).items()
    }
    rebuilt = rebuild_fx(driver, imported.out_spec, segment_handlers=handlers)
    eager = torch.fx.GraphModule(torch.nn.Module(), graph)
    torch.testing.assert_close(rebuilt(x, weight), eager(x, weight))


@requires_interpreter
def test_triton_launch_preserves_overlapping_split_operands(monkeypatch):
    monkeypatch.setattr(kashi_triton, "_written_tensors", lambda node, _: [1])
    graph = _split_launch_graph(
        torch.ops.aten.split.Tensor, 2, read="overlapping origin", sibling_operand=True
    )
    x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    weight = torch.eye(4)
    eager = torch.fx.GraphModule(torch.nn.Module(), graph)
    _, rebuilt = _import(graph, x, weight)
    torch.testing.assert_close(rebuilt(x, weight), eager(x, weight))


@(pytest.mark.rocm if torch.version.hip else pytest.mark.cuda)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU device required")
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


@requires_interpreter
def test_triton_launch_functional_runs_eagerly():
    """Run eagerly, the functional op leaves its operands unchanged and
    allocates the buffers it is asked to."""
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
