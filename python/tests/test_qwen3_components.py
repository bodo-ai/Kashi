import operator
from importlib import import_module

import pytest
import torch
from fx_test_utils import META_KEYS, RecordExamples, assert_tree_close, compile_graph
from kashi.importer import import_fx
from kashi.iree_backend import compile_iree_backend
from torch._subclasses.fake_tensor import FakeTensorMode


def test_cpu_rms_normalization():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    weight = graph.placeholder("weight")
    squared = graph.call_method("pow", (x, 2))
    variance = graph.call_method("mean", (squared,), {"dim": -1, "keepdim": True})
    stabilized = graph.call_function(operator.add, (variance, 1e-6))
    scale = graph.call_function(torch.rsqrt, (stabilized,))
    normalized = graph.call_function(operator.mul, (x, scale))
    graph.output(graph.call_function(operator.mul, (normalized, weight)))
    inputs = (torch.tensor([[1.0, -2.0], [3.0, 4.0]]), torch.tensor([0.5, 2.0]))
    original, compiled = compile_graph(graph, *inputs)

    torch.testing.assert_close(compiled(*inputs), original(*inputs))


def test_float_method_preserves_bfloat16_values():
    graph = torch.fx.Graph()
    weight = graph.placeholder("weight")
    graph.output(graph.call_method("float", (weight,)))
    source = torch.tensor([1.25, -2.5, 0.125], dtype=torch.bfloat16)
    _, compiled = compile_graph(graph, source)
    actual = compiled(source)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, source.float())


@pytest.mark.parametrize("dims", [(0, 2, 1), (-1, -2, 0), ((2, 0, 1),)])
def test_permute_method_preserves_layout_and_values(dims):
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    graph.output(graph.call_method("permute", (source, *dims)))
    value = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    original, compiled = compile_graph(graph, value)
    expected, actual = original(value), compiled(value)
    torch.testing.assert_close(actual, expected)
    assert actual.stride() == expected.stride()


def test_numpy_t_packet_preserves_transposed_weight():
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    graph.output(graph.call_function(torch.ops.aten.numpy_T, (source,)))
    value = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    _, compiled = compile_graph(graph, value)
    result = compiled(value)
    torch.testing.assert_close(result, value.T)
    assert result.stride() == value.T.stride()


@pytest.mark.parametrize("kwargs", [{}, {"memory_format": torch.contiguous_format}])
def test_contiguous_method_copies_noncontiguous_input(kwargs):
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    graph.output(graph.call_method("contiguous", (source,), kwargs))
    value = torch.arange(24, dtype=torch.float32).reshape(4, 6).t()
    _, compiled = compile_graph(graph, value)
    result = compiled(value)
    torch.testing.assert_close(result, value)
    assert result.is_contiguous()
    assert result.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()


def test_contiguous_channels_last_preserves_memory_format():
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    graph.output(
        graph.call_method(
            "contiguous", (source,), {"memory_format": torch.channels_last}
        )
    )
    value = torch.arange(120, dtype=torch.float32).reshape(2, 3, 4, 5)
    _, compiled = compile_graph(graph, value)
    result = compiled(value)
    torch.testing.assert_close(result, value)
    assert result.is_contiguous(memory_format=torch.channels_last)


@pytest.mark.parametrize(
    "kwargs", [{}, {"dtype": torch.bfloat16, "memory_format": torch.contiguous_format}]
)
def test_empty_like_preserves_allocation_properties(kwargs):
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    graph.output(graph.call_function(torch.empty_like, (source,), kwargs))
    value = torch.arange(24, dtype=torch.float32).reshape(4, 6).t()
    original, compiled = compile_graph(graph, value)
    expected, actual = original(value), compiled(value)
    assert (actual.shape, actual.dtype, actual.device, actual.stride()) == (
        expected.shape,
        expected.dtype,
        expected.device,
        expected.stride(),
    )
    assert actual.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()


def test_empty_like_rejects_requires_grad_instead_of_dropping_it():
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    graph.output(
        graph.call_function(torch.empty_like, (source,), {"requires_grad": True})
    )
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    with pytest.raises(NotImplementedError, match="requires_grad"):
        import_fx(gm)


def test_flatten_method_preserves_values_and_shape():
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    graph.output(graph.call_method("flatten", (source, -2)))
    value = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    _, compiled = compile_graph(graph, value)
    torch.testing.assert_close(compiled(value), value.reshape(2, 12))


def test_zeros_uses_runtime_shape_and_dtype():
    def zeros(source):
        return torch.zeros((source.size(0), 3), dtype=torch.bfloat16)

    compiled = torch.compile(
        zeros, backend=compile_iree_backend, dynamic=True, fullgraph=True
    )
    for rows in (2, 5):
        value = compiled(torch.ones(rows, 3))
        torch.testing.assert_close(value, torch.zeros(rows, 3, dtype=torch.bfloat16))


@pytest.mark.parametrize("target", [torch.empty, torch.zeros])
def test_allocation_keyword_size_preserves_shape(target):
    graph = torch.fx.Graph()
    graph.output(graph.call_function(target, (), {"size": [2, 3]}))
    _, compiled = compile_graph(graph)
    result = compiled()
    assert result.shape == (2, 3)
    if target is torch.zeros:
        torch.testing.assert_close(result, torch.zeros(2, 3))


@pytest.mark.parametrize("target", [torch.empty, torch.zeros])
@pytest.mark.parametrize("requires_grad", [False, None])
def test_allocation_accepts_disabled_gradients(target, requires_grad):
    graph = torch.fx.Graph()
    graph.output(
        graph.call_function(target, ([2, 3],), {"requires_grad": requires_grad})
    )
    _, compiled = compile_graph(graph)
    assert not compiled().requires_grad


@pytest.mark.parametrize("target", [torch.empty, torch.zeros])
@pytest.mark.parametrize(
    "args,kwargs,match",
    [
        (([2, 3],), {"out": None}, "out"),
        (([2, 3],), {"size": [2, 3]}, "Duplicate"),
        (([2, 3],), {"requires_grad": True}, "requires_grad"),
        ((), {}, "Missing"),
    ],
)
def test_invalid_allocation_arguments_are_rejected(target, args, kwargs, match):
    graph = torch.fx.Graph()
    graph.output(graph.call_function(target, args, kwargs))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    with pytest.raises(NotImplementedError, match=match):
        import_fx(gm)


def test_zeros_out_is_not_silently_discarded():
    graph = torch.fx.Graph()
    output = graph.placeholder("output")
    graph.call_function(torch.zeros, ([2, 3],), {"out": output})
    graph.output(output)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    with FakeTensorMode() as mode:
        RecordExamples(gm).run(mode.from_tensor(torch.ones(2, 3)))
    with pytest.raises(NotImplementedError, match="out"):
        import_fx(gm)


def test_cpu_gated_activation():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    reshaped = graph.call_method("reshape", (x, -1, 4))
    gate = graph.call_function(operator.getitem, (reshaped, (Ellipsis, slice(None, 2))))
    value = graph.call_function(
        operator.getitem, (reshaped, (Ellipsis, slice(2, None)))
    )
    activated = graph.call_function(torch.nn.functional.silu, (gate,))
    graph.output(graph.call_function(operator.mul, (activated, value)))
    x_value = torch.tensor([[-2.0, -0.5, 1.5, 2.0], [0.0, 3.0, -1.0, 4.0]])
    original, compiled = compile_graph(graph, x_value)

    torch.testing.assert_close(compiled(x_value), original(x_value))


@pytest.mark.parametrize("meta_key", META_KEYS)
def test_import_rotary_cache_int32_indices(meta_key):
    graph = torch.fx.Graph()
    cache = graph.placeholder("cache")
    positions = graph.placeholder("positions")
    graph.output(graph.call_function(operator.getitem, (cache, positions)))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    with FakeTensorMode():
        RecordExamples(gm, meta_key).run(
            torch.empty(5, 4, dtype=torch.bfloat16),
            torch.empty(2, 2, dtype=torch.int32),
        )
    module = import_fx(gm)
    assert module.operation.verify()
    text = str(module)
    assert "torch.aten.index.Tensor" in text
    assert "!torch.vtensor<[2,2],si32>" in text
    assert "!torch.vtensor<[2,2,4],bf16>" in text


@pytest.mark.parametrize("meta_key", META_KEYS)
def test_cpu_rotary_cache_tensor_index(meta_key):
    graph = torch.fx.Graph()
    cache = graph.placeholder("cache")
    positions = graph.placeholder("positions")
    graph.output(graph.call_function(operator.getitem, (cache, positions)))
    values = torch.arange(20, dtype=torch.bfloat16).reshape(5, 4)
    for positions in (
        torch.tensor([2, 0, 2]),
        torch.tensor([[4, -1], [1, 3]]),
        torch.tensor([], dtype=torch.int64),
    ):
        _, compiled = compile_graph(graph, values, positions, meta_key=meta_key)
        result = compiled(values, positions)
        torch.testing.assert_close(result, values[positions])
        assert (
            result.untyped_storage().data_ptr() != values.untyped_storage().data_ptr()
        )


def test_scalar_tensor_index_is_not_silently_copied():
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    index = graph.placeholder("index")
    selected = graph.call_function(operator.getitem, (source, index))
    graph.output(selected)
    values = torch.arange(12).reshape(3, 4)
    examples = ((source, values), (index, torch.tensor(1)), (selected, values[1]))
    with FakeTensorMode() as mode:
        for node, value in examples:
            node.meta["val"] = mode.from_tensor(value)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    with pytest.raises(NotImplementedError, match="Unsupported tensor indexing"):
        import_fx(gm)


@pytest.mark.parametrize("args", [(5,), (-3, 5), (-3, 5, 2)])
def test_arange_preserves_factory_overloads(args):
    graph = torch.fx.Graph()
    kwargs = {"dtype": torch.int32, "device": torch.device("cpu")}
    graph.output(graph.call_function(torch.arange, args, kwargs))
    _, compiled = compile_graph(graph)
    torch.testing.assert_close(compiled(), torch.arange(*args, dtype=torch.int32))


@pytest.mark.parametrize("kind", ["out", "requires_grad"])
def test_arange_rejects_unsupported_effects(kind):
    graph = torch.fx.Graph()
    if kind == "out":
        output = graph.placeholder("output")
        result = graph.call_function(torch.arange, (5,), {"out": output})
    else:
        result = graph.call_function(
            torch.arange, (5,), {"dtype": torch.float32, "requires_grad": True}
        )
    graph.output(result)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    with pytest.raises(NotImplementedError, match="Unsupported arange"):
        import_fx(gm)


def test_integer_tensor_index_remains_a_view():
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    graph.output(graph.call_function(operator.getitem, (source, -1)))
    values = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    _, compiled = compile_graph(graph, values)
    result = compiled(values)
    torch.testing.assert_close(result, values[-1])
    result[0] = 123
    assert values[-1, 0].item() == 123


def test_cpu_multimodal_rotary_embedding():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    with set_current_vllm_config(VllmConfig()):
        rotary = MRotaryEmbedding(
            head_size=8,
            rotary_dim=8,
            max_position_embeddings=32,
            base=10000,
            is_neox_style=True,
            dtype=torch.bfloat16,
            mrope_section=[2, 1, 1],
            mrope_interleaved=True,
            positions_factor=1,
        )
    positions = torch.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 4]])
    query = torch.linspace(-1, 1, 48, dtype=torch.bfloat16).reshape(3, 16)
    key = torch.linspace(-2, 2, 24, dtype=torch.bfloat16).reshape(3, 8)
    expected = rotary.forward_native(positions, query, key)
    torch._dynamo.reset()
    compiled = torch.compile(
        rotary.forward_native, backend=compile_iree_backend, fullgraph=True
    )
    assert_tree_close(compiled(positions, query, key), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_mrope_kernel():
    import_module("vllm.model_executor.layers.rotary_embedding.mrope")

    def rotate(positions, q, k, cache):
        q, k = q * 2, k * 2
        before = torch.ops.aten.clone.default(q) + 1
        torch.ops.vllm.mrope(positions, q, k, cache, 8, 8, 2, 1, 1, True, True)
        return before, q.reshape(q.shape), k.reshape(k.shape)

    positions = torch.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 4]], device="cuda")
    q, k, cache = (
        torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        for shape in ((3, 16), (3, 8), (32, 8))
    )
    inputs = positions, q, k, cache
    expected = rotate(*inputs)
    assert not torch.equal(expected[1], q * 2)
    torch._dynamo.reset()
    compiled = torch.compile(rotate, backend=compile_iree_backend, fullgraph=True)

    saved = q.clone(), k.clone()
    for actual, value in zip(compiled(*inputs), expected, strict=True):
        torch.testing.assert_close(actual, value, rtol=0, atol=0)
    assert torch.equal(q, saved[0]) and torch.equal(k, saved[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_split_mrope_kernel(dynamic):
    import_module("vllm.model_executor.layers.rotary_embedding.mrope")

    def rotate(positions, hidden, cache):
        q, k, v = (hidden * 2).split([16, 8, 8], dim=-1)
        q_shape, k_shape = q.shape, k.shape
        torch.ops.vllm.mrope(positions, q, k, cache, 8, 8, 2, 1, 1, True, True)
        return q.reshape(q_shape), k.reshape(k_shape), v + 1

    positions = torch.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 4]], device="cuda")
    hidden, cache = (
        torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        for shape in ((3, 32), (32, 8))
    )
    inputs = positions, hidden, cache
    expected = rotate(*inputs)
    assert not torch.equal(expected[0], hidden[:, :16] * 2)
    torch._dynamo.reset()
    compiled = torch.compile(
        rotate, backend=compile_iree_backend, fullgraph=True, dynamic=dynamic
    )
    for actual, value in zip(compiled(*inputs), expected, strict=True):
        torch.testing.assert_close(actual, value, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_silu_and_mul_kernel():
    import_module("vllm._custom_ops")

    def silu_and_mul(x):
        out = torch.empty((x.shape[0], 4), dtype=x.dtype, device=x.device)
        torch.ops._C.silu_and_mul(out, x)
        return out

    x = torch.randn(3, 8, dtype=torch.bfloat16, device="cuda")
    expected = silu_and_mul(x)
    torch._dynamo.reset()
    compiled = torch.compile(silu_and_mul, backend=compile_iree_backend, fullgraph=True)
    torch.testing.assert_close(compiled(x), expected, rtol=0, atol=0)


def test_split_literal_sections_preserve_nested_tuple_output():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    chunks = graph.call_method("split", (x, [1, 2, 1]), {"dim": -1})
    graph.output({"parts": [chunks, x]})
    original, compiled = compile_graph(graph, torch.arange(8).reshape(2, 4))

    for x_value in (torch.arange(8).reshape(2, 4), torch.arange(12).reshape(3, 4)):
        assert_tree_close(compiled(x_value), original(x_value))


def test_scalar_split_output_does_not_freeze_example_arity():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_method("split", (x, 2)))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    with FakeTensorMode() as mode:
        RecordExamples(gm).run(mode.from_tensor(torch.randn(5, 3)))

    with pytest.raises(NotImplementedError, match="statically sized sections"):
        import_fx(gm)


@pytest.mark.parametrize(
    "method,args,kwargs",
    [
        ("long", (), {"unexpected": True}),
        ("size", (0,), {"dim": 1}),
        ("split", (2, 0), {"dim": 1}),
        ("view", (2, 2), {"unexpected": True}),
        ("float", (), {"unexpected": True}),
        ("permute", (0, 1), {"unexpected": True}),
        ("contiguous", (1,), {}),
        ("flatten", (0, 1), {"end_dim": 0}),
    ],
)
def test_invalid_method_arguments_are_not_silently_discarded(method, args, kwargs):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    with FakeTensorMode() as mode:
        x.meta["example_value"] = mode.from_tensor(torch.randn(2, 2))
    graph.output(graph.call_method(method, (x, *args), kwargs))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    with pytest.raises((NotImplementedError, TypeError, ValueError)):
        import_fx(gm)
