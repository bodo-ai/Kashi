"""Qwen3 FX normalization through the real importer and reconstructor."""

import operator

import pytest
import torch
from fx_test_utils import RecordExamples, assert_tree_close, compile_fx, round_trip
from kashi.importer import import_fx
from torch._subclasses.fake_tensor import FakeTensorMode


def test_cpu_rms_normalization_round_trip():
    """CPU RMS normalization preserves reduction and broadcast arithmetic."""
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
    original, rebuilt = round_trip(graph, *inputs)

    torch.testing.assert_close(rebuilt(*inputs), original(*inputs))


def test_float_method_preserves_bfloat16_values():
    """Normalization weights are promoted to float32 before arithmetic."""
    graph = torch.fx.Graph()
    weight = graph.placeholder("weight")
    graph.output(graph.call_method("float", (weight,)))
    source = torch.tensor([1.25, -2.5, 0.125], dtype=torch.bfloat16)
    _, rebuilt = round_trip(graph, source)
    actual = rebuilt(source)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, source.float())


@pytest.mark.parametrize("dims", [(0, 2, 1), (-1, -2, 0), ((2, 0, 1),)])
def test_permute_method_preserves_layout_and_values(dims):
    """Activation scales retain the kernel's expected layout."""
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    graph.output(graph.call_method("permute", (source, *dims)))
    value = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    original, rebuilt = round_trip(graph, value)
    expected, actual = original(value), rebuilt(value)
    torch.testing.assert_close(actual, expected)
    assert actual.stride() == expected.stride()


def test_numpy_t_packet_preserves_transposed_weight():
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    graph.output(graph.call_function(torch.ops.aten.numpy_T, (source,)))
    value = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    _, rebuilt = round_trip(graph, value)
    result = rebuilt(value)
    torch.testing.assert_close(result, value.T)
    assert result.stride() == value.T.stride()


@pytest.mark.parametrize("kwargs", [{}, {"memory_format": torch.contiguous_format}])
def test_contiguous_method_copies_noncontiguous_input(kwargs):
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    graph.output(graph.call_method("contiguous", (source,), kwargs))
    value = torch.arange(24, dtype=torch.float32).reshape(4, 6).t()
    _, rebuilt = round_trip(graph, value)
    result = rebuilt(value)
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
    _, rebuilt = round_trip(graph, value)
    result = rebuilt(value)
    torch.testing.assert_close(result, value)
    assert result.is_contiguous(memory_format=torch.channels_last)


@pytest.mark.parametrize(
    "kwargs", [{}, {"dtype": torch.bfloat16, "memory_format": torch.contiguous_format}]
)
def test_empty_like_preserves_allocation_properties(kwargs):
    """The rebuilt allocation honors input layout and explicit overrides."""
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    graph.output(graph.call_function(torch.empty_like, (source,), kwargs))
    value = torch.arange(24, dtype=torch.float32).reshape(4, 6).t()
    original, rebuilt = round_trip(graph, value)
    expected, actual = original(value), rebuilt(value)
    assert (actual.shape, actual.dtype, actual.device, actual.stride()) == (
        expected.shape,
        expected.dtype,
        expected.device,
        expected.stride(),
    )
    assert actual.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()


def test_empty_like_rejects_requires_grad_instead_of_dropping_it():
    """The ATen allocation cannot silently discard a requested gradient."""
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
    _, rebuilt = round_trip(graph, value)
    torch.testing.assert_close(rebuilt(value), value.reshape(2, 12))


def test_zeros_uses_runtime_shape_and_dtype():
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    rows = graph.call_method("size", (source, 0))
    result = graph.call_function(torch.zeros, ((rows, 3),), {"dtype": torch.bfloat16})
    graph.output(result)
    _, rebuilt = round_trip(graph, torch.ones(2, 3))
    for rows in (2, 5):
        value = rebuilt(torch.ones(rows, 3))
        torch.testing.assert_close(value, torch.zeros(rows, 3, dtype=torch.bfloat16))


@pytest.mark.parametrize("target", [torch.empty, torch.zeros])
def test_allocation_keyword_size_preserves_shape(target):
    graph = torch.fx.Graph()
    graph.output(graph.call_function(target, (), {"size": [2, 3]}))
    _, rebuilt = round_trip(graph)
    result = rebuilt()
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
    _, rebuilt = round_trip(graph)
    assert not rebuilt().requires_grad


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


def test_cpu_gated_activation_round_trip():
    """CPU gating keeps reshape, trailing slices and SiLU semantics."""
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
    original, rebuilt = round_trip(graph, x_value)

    torch.testing.assert_close(rebuilt(x_value), original(x_value))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("meta_key", ["val", "example_value"])
def test_cpu_rotary_cache_tensor_index_round_trip(dtype, meta_key):
    """Position tensors select copies of cache rows, including negative indices."""
    graph = torch.fx.Graph()
    cache = graph.placeholder("cache")
    positions = graph.placeholder("positions")
    graph.output(graph.call_function(operator.getitem, (cache, positions)))
    values = torch.arange(20, dtype=torch.bfloat16).reshape(5, 4)
    example = torch.tensor([2, 0, 2], dtype=dtype)
    _, rebuilt = round_trip(graph, values, example, meta_key=meta_key)

    for positions in (
        example,
        torch.tensor([[4, -1], [1, 3]], dtype=dtype),
        torch.tensor([], dtype=dtype),
    ):
        result = rebuilt(values, positions)
        torch.testing.assert_close(result, values[positions])
        assert (
            result.untyped_storage().data_ptr() != values.untyped_storage().data_ptr()
        )


def test_scalar_tensor_index_is_not_silently_copied():
    """Scalar tensor indexing is a view, unlike ATen's advanced indexing."""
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
def test_arange_round_trip_preserves_factory_overloads(args):
    """Generated channel indices retain their range and integer dtype."""
    graph = torch.fx.Graph()
    graph.output(graph.call_function(torch.arange, args, {"dtype": torch.int32}))
    _, rebuilt = round_trip(graph)
    torch.testing.assert_close(rebuilt(), torch.arange(*args, dtype=torch.int32))


@pytest.mark.parametrize("kind", ["out", "requires_grad"])
def test_arange_rejects_unsupported_effects(kind):
    """An out write or requested autograd must never be silently discarded."""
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
    """Selecting an axis by an integer must keep storage aliasing."""
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    graph.output(graph.call_function(operator.getitem, (source, -1)))
    values = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    _, rebuilt = round_trip(graph, values)
    result = rebuilt(values)
    torch.testing.assert_close(result, values[-1])
    result[0] = 123
    assert values[-1, 0].item() == 123


@pytest.mark.usefixtures("isolated_dynamo")
def test_cpu_multimodal_rotary_embedding_round_trip():
    """The real CPU MRoPE path preserves interleaved query and key rotations."""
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
    compiled = torch.compile(rotary.forward_native, backend=compile_fx, fullgraph=True)
    assert_tree_close(compiled(positions, query, key), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.usefixtures("isolated_dynamo")
def test_mrope_kernel_round_trip():
    """vLLM's real in-place MRoPE kernel gives the same result when rebuilt."""
    import vllm.model_executor.layers.rotary_embedding.mrope  # noqa: F401

    def rotate(positions, q, k, cache):
        q, k = q * 2, k * 2
        before = q + 1
        torch.ops.vllm.mrope(positions, q, k, cache, 8, 8, 2, 1, 1, True, True)
        return before, q.reshape(q.shape), k.reshape(k.shape)

    positions = torch.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 4]], device="cuda")
    q, k, cache = (
        torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        for shape in ((3, 16), (3, 8), (32, 8))
    )
    inputs = positions, q, k, cache
    expected = rotate(*inputs)
    assert not torch.equal(expected[1], q * 2)  # the kernel rotated its input
    compiled = torch.compile(rotate, backend=compile_fx, fullgraph=True)

    saved = q.clone(), k.clone()
    for actual, value in zip(compiled(*inputs), expected, strict=True):
        torch.testing.assert_close(actual, value, rtol=0, atol=0)
    # The in-place op must not write to the caller's tensors.
    assert torch.equal(q, saved[0]) and torch.equal(k, saved[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
@pytest.mark.usefixtures("isolated_dynamo")
def test_split_mrope_kernel_round_trip(dynamic):
    """Attention without query/key norms rotates two pieces of one split. The
    third piece, which shares their storage, is read afterwards."""
    import vllm.model_executor.layers.rotary_embedding.mrope  # noqa: F401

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
    compiled = torch.compile(
        rotate, backend=compile_fx, fullgraph=True, dynamic=dynamic
    )
    for actual, value in zip(compiled(*inputs), expected, strict=True):
        torch.testing.assert_close(actual, value, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.usefixtures("isolated_dynamo")
def test_silu_and_mul_kernel_round_trip():
    """vLLM's real silu_and_mul kernel gives the same result when rebuilt."""
    import vllm._custom_ops  # noqa: F401

    def silu_and_mul(x):
        out = torch.empty((x.shape[0], 4), dtype=x.dtype, device=x.device)
        torch.ops._C.silu_and_mul(out, x)
        return out

    x = torch.randn(3, 8, dtype=torch.bfloat16, device="cuda")
    expected = silu_and_mul(x)
    compiled = torch.compile(silu_and_mul, backend=compile_fx, fullgraph=True)
    torch.testing.assert_close(compiled(x), expected, rtol=0, atol=0)


def test_split_literal_sections_preserve_nested_tuple_output():
    """Fixed split sections preserve tuple outputs nested in other containers."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    chunks = graph.call_method("split", (x, [1, 2, 1]), {"dim": -1})
    graph.output({"parts": [chunks, x]})
    original, rebuilt = round_trip(graph, torch.arange(8).reshape(2, 4))

    for x_value in (torch.arange(8).reshape(2, 4), torch.arange(12).reshape(3, 4)):
        expected = original(x_value)
        assert len(expected["parts"][0]) == 3
        # Tree comparison also checks the dict/list/tuple container types.
        assert_tree_close(rebuilt(x_value), expected)


def test_scalar_split_output_does_not_freeze_example_arity():
    """Direct scalar split output must not specialize its length to an example."""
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
    """Unsupported method arguments fail rather than changing semantics."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    with FakeTensorMode() as mode:
        x.meta["example_value"] = mode.from_tensor(torch.randn(2, 2))
    graph.output(graph.call_method(method, (x, *args), kwargs))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    with pytest.raises((NotImplementedError, TypeError, ValueError)):
        import_fx(gm)
