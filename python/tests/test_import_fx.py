import operator
import re

import pytest
import torch
import vllm._custom_ops
import vllm.model_executor.layers.attention.attention
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn
import vllm.model_executor.layers.rotary_embedding.mrope  # noqa: F401
from kashi.importer import import_fx
from kashi.mlir_to_fx import rebuild_fx
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils import _pytree as pytree
from vllm.model_executor.layers.mamba.ops.cpu.gdn_attention import (
    register_cpu_gdn_attention_ops,
)

register_cpu_gdn_attention_ops()


@pytest.mark.parametrize(
    "linear",
    [torch.ops.aten.linear.default, torch._C._nn.linear],
    ids=["aten.linear.default", "torch._C._nn.linear"],
)
@pytest.mark.parametrize("meta_key", ["val", "example_value"])
def test_import_fx_preserves_aten_linear(linear, meta_key):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    weight = graph.placeholder("weight")
    bias = graph.placeholder("bias")
    y = graph.call_function(linear, (x, weight, bias))
    graph.output(y)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    with FakeTensorMode():
        example_inputs = [torch.randn(2, 4), torch.randn(3, 4), torch.randn(3)]

        for node, value in zip(graph.find_nodes(op="placeholder"), example_inputs):
            node.meta[meta_key] = value

        y.meta[meta_key] = linear(*example_inputs)

    result = import_fx(gm)

    assert result.module.operation.verify()
    assert "torch.aten.linear" in str(result.module)


@pytest.mark.parametrize(
    "embedding, indices_first, kwargs",
    [
        (torch.ops.aten.embedding.default, False, {}),
        (
            torch.nn.functional.embedding,
            True,
            {
                "padding_idx": None,
                "max_norm": None,
                "norm_type": 2.0,
                "scale_grad_by_freq": False,
                "sparse": False,
            },
        ),
    ],
    ids=["aten.embedding.default", "torch.nn.functional.embedding"],
)
def test_import_fx_preserves_aten_embedding(embedding, indices_first, kwargs):
    graph = torch.fx.Graph()
    weight = graph.placeholder("weight")
    indices = graph.placeholder("indices")
    args = (indices, weight) if indices_first else (weight, indices)
    y = graph.call_function(embedding, args, kwargs)
    graph.output(y)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    with FakeTensorMode():
        example_inputs = [torch.randn(10, 4), torch.tensor([1, 3, 5])]
        weight.meta["val"], indices.meta["val"] = example_inputs
        y.meta["val"] = torch.ops.aten.embedding.default(*example_inputs)

    result = import_fx(gm)

    assert result.module.operation.verify()
    assert "torch.aten.embedding" in str(result.module)


@pytest.mark.parametrize(
    "op, target, shape",
    [
        ("call_function", torch.ops.aten.view.default, ([3, 2],)),
        ("call_method", "view", (3, 2)),
    ],
    ids=["aten.view.default", "Tensor.view"],
)
def test_import_fx_preserves_aten_view(op, target, shape):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    y = graph.create_node(op, target, (x, *shape))
    graph.output(y)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    with FakeTensorMode():
        example_inputs = [torch.randn(2, 3)]
        x.meta["val"] = example_inputs[0]
        y.meta["val"] = example_inputs[0].view(3, 2)

    result = import_fx(gm)

    assert result.module.operation.verify()
    assert "torch.aten.view" in str(result.module)


def test_import_fx_rewrites_tensor_t():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    y = graph.call_method("t", (x,))
    graph.output(y)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    with FakeTensorMode():
        x.meta["val"] = torch.randn(2, 3)
        y.meta["val"] = x.meta["val"].t()

    result = import_fx(gm)

    assert result.module.operation.verify()
    assert "torch.aten.t " in str(result.module)


def test_import_fx_rejects_tensor_t_with_extra_arguments():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_method("t", (x, 0)))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    with pytest.raises(NotImplementedError, match="Unsupported Tensor.t"):
        import_fx(gm)


@pytest.mark.parametrize(
    "op, target",
    [
        ("call_function", torch.ops.aten.chunk.default),
        ("call_function", torch.chunk),
        ("call_method", "chunk"),
    ],
    ids=["aten.chunk.default", "torch.chunk", "Tensor.chunk"],
)
def test_import_fx_preserves_chunk_with_getitem(op, target):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    chunks = graph.create_node(op, target, (x, 2), {"dim": -1})
    first = graph.call_function(operator.getitem, (chunks, 0))
    second = graph.call_function(operator.getitem, (chunks, 1))
    graph.output((first, second))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    with FakeTensorMode():
        example_inputs = [torch.randn(2, 6)]
        x.meta["val"] = example_inputs[0]
        chunk_vals = example_inputs[0].chunk(2, dim=-1)
        chunks.meta["val"] = chunk_vals
        first.meta["val"], second.meta["val"] = chunk_vals

    result = import_fx(gm)

    assert result.module.operation.verify()
    assert "torch.aten.chunk" in str(result.module)


@pytest.mark.parametrize(
    "empty",
    [torch.ops.aten.empty.memory_format, torch.empty],
    ids=["aten.empty.memory_format", "torch.empty"],
)
def test_import_fx_preserves_aten_empty(empty):
    graph = torch.fx.Graph()
    y = graph.call_function(
        empty, ([2, 3],), {"dtype": torch.float16, "device": torch.device("cpu")}
    )
    graph.output(y)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    with FakeTensorMode():
        y.meta["val"] = torch.empty(2, 3, dtype=torch.float16, device="cpu")

    result = import_fx(gm)

    assert result.module.operation.verify()
    module = str(result.module)
    assert "torch.aten.empty.memory_format" in module
    assert "f16" in module


@pytest.mark.parametrize(
    "args, kwargs, shape, dtype",
    [
        ((1,), {}, (1,), torch.float32),
        ((2, 3), {}, (2, 3), torch.float32),
        (((3, 2),), {}, (3, 2), torch.float32),
        ((), {"size": (4,), "dtype": torch.float16}, (4,), torch.float16),
    ],
)
def test_import_fx_roundtrips_tensor_new_empty(args, kwargs, shape, dtype):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    out = graph.call_method("new_empty", (x, *args), kwargs)
    graph.output(out)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    with FakeTensorMode():
        x.meta["val"] = torch.zeros(2)
        out.meta["val"] = x.meta["val"].new_empty(*args, **kwargs)

    result = import_fx(gm)
    rebuilt = rebuild_fx(result.module, result.out_spec)
    value = rebuilt(torch.zeros(2))
    assert (value.shape, value.dtype, value.device.type) == (shape, dtype, "cpu")


def test_import_fx_preserves_torch_size_feeding_empty():
    graph = torch.fx.Graph()
    size = graph.call_function(torch.Size, ([2, 3],))
    y = graph.call_function(
        torch.empty, (size,), {"dtype": torch.float32, "device": torch.device("cpu")}
    )
    graph.output(y)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    with FakeTensorMode():
        size.meta["val"] = torch.Size([2, 3])
        y.meta["val"] = torch.empty(2, 3, dtype=torch.float32, device="cpu")

    result = import_fx(gm)

    assert result.module.operation.verify()
    assert "torch.aten.empty.memory_format" in str(result.module)


def _view_graph(output):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    y = graph.call_function(torch.ops.aten.view.default, (x, [6]))
    graph.output(output(y))
    with FakeTensorMode():
        x.meta["val"] = torch.randn(2, 3)
        y.meta["val"] = torch.randn(6)
    return torch.fx.GraphModule(torch.nn.Module(), graph)


@pytest.mark.parametrize(
    "output",
    [lambda y: y, lambda y: (y,), lambda y: (y, y)],
    ids=["bare", "one-tuple", "two-tuple"],
)
def test_import_fx_records_out_spec(output):
    result = import_fx(_view_graph(output))

    assert result.out_spec == pytree.tree_flatten(output(0))[1]


# --- Symbolic sizes, custom operators and opaque inputs. --------------------


def _captured_ops_model():
    import kashi_test_ops

    x = torch.randn(3, 4)
    torch._dynamo.mark_dynamic(x, 0)
    model = kashi_test_ops.OpsModel(kashi_test_ops.Tag(2.0), kashi_test_ops.Tag(3.0))
    return kashi_test_ops.capture(model, x)


def _main_signature(text):
    return next(line for line in text.splitlines() if "func.func @main" in line)


@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_symbolic_size_feeding_empty():
    gm, _ = _captured_ops_model()
    assert gm.graph.find_nodes(op="call_function", target=torch.Size)

    text = str(import_fx(gm).module)

    signature = _main_signature(text)
    assert "!torch.int" in signature
    assert "!torch.vtensor<[?,4],f32>" in signature
    sym_arg = signature.split("@main(")[1].split(",")
    sym_arg = next(a.split(":")[0].strip() for a in sym_arg if "!torch.int" in a)
    assert re.search(rf"torch\.prim\.ListConstruct {re.escape(sym_arg)}, %int4\b", text)
    assert re.search(
        r"torch\.aten\.empty\.memory_format .* -> !torch\.vtensor<\[\?,4\],f32>", text
    )
    assert "torch.constant.int 3" not in text


@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_custom_ops_and_opaque_inputs():
    gm, _ = _captured_ops_model()

    result = import_fx(gm)
    text = str(result.module)

    assert result.module.operation.verify()
    assert _main_signature(text).count("!torch.any") == 2
    assert 'torch.operator "torch.kashi_test.scale"' in text
    write = next(l for l in text.splitlines() if '"torch.kashi_test.write"' in l)
    assert write.rstrip().endswith("-> ()")


def test_dropped_assertion_preserves_custom_op_mutation_contract():
    """A removed assertion must not make the preceding buffer write read-only."""
    import packed_effects_test_utils  # noqa: F401
    from iree.compiler import ir

    x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    weight = torch.tensor([1.0, 2.0, 3.0, 4.0])
    out = torch.full((4,), -1.0)
    inputs = (x, weight, out, torch.tensor(True))
    graph = torch.fx.Graph()
    nodes = []
    with FakeTensorMode() as mode:
        for name, value in zip(("source", "weight", "out", "condition"), inputs):
            node = graph.placeholder(name)
            node.meta["val"] = mode.from_tensor(value)
            nodes.append(node)
    source, scale, buffer, condition = nodes
    write = graph.call_function(
        torch.ops.kashi_packed_effects.write.default, (source, scale, buffer)
    )
    write.meta["val"] = None
    assertion = graph.call_function(
        torch.ops.aten._assert_async.msg, (condition, "write completed")
    )
    assertion.meta["val"] = None
    graph.output(buffer)
    result = import_fx(torch.fx.GraphModule(torch.nn.Module(), graph))

    (main,) = result.module.body.operations
    (operation,) = (
        op
        for op in main.regions[0].blocks[0].operations
        if op.operation.name == "torch.operator"
    )
    assert list(
        ir.DenseI64ArrayAttr(operation.attributes["kashi.schema_mutable_operands"])
    ) == [2]
    rebuilt = rebuild_fx(result.module, result.out_spec)
    expected = torch.tensor([5.0, 8.0, 11.0, 14.0])
    torch.testing.assert_close(rebuilt(*inputs), expected)
    torch.testing.assert_close(out, expected)


def test_import_fx_rejects_multi_overload_packet():
    graph = torch.fx.Graph()
    a, b = graph.placeholder("a"), graph.placeholder("b")
    y = graph.call_function(torch.ops.aten.add, (a, b))
    graph.output(y)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    with FakeTensorMode():
        for node, value in [
            (a, torch.randn(2)),
            (b, torch.randn(2)),
            (y, torch.randn(2)),
        ]:
            node.meta["val"] = value

    with pytest.raises(
        NotImplementedError, match="Ambiguous overload packet.*aten.add"
    ):
        import_fx(gm)


@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_opaque_hook_is_not_global():
    from iree.compiler.extras import fx_importer

    before = fx_importer.ContextCache.value_info_to_type
    gm, _ = _captured_ops_model()
    try:
        import_fx(gm)
    except NotImplementedError:
        pass
    assert fx_importer.ContextCache.value_info_to_type is before


# --- vLLM attention is imported in functional form. -------------------------

ATTENTION = torch.ops.vllm.unified_attention_with_output
KV_UPDATE = torch.ops.vllm.unified_kv_cache_update


class _StopCapture(Exception):
    pass


def _capture_attention(body, *extra, dynamic=None):
    """Capture ``body(q, k, v, layer_name, *extra)`` with Dynamo without running
    it: real vLLM attention needs vLLM's forward context."""
    from vllm.utils.torch_utils import LayerName

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_name = LayerName("layer.0")

        def forward(self, q, k, v, *extra):
            return body(q, k, v, self.layer_name, *extra)

    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        raise _StopCapture

    q, k, v = (torch.randn(3, 2, 4) for _ in range(3))
    with pytest.raises(Exception, match="_StopCapture"):
        torch.compile(Model(), backend=backend, fullgraph=True, dynamic=dynamic)(
            q, k, v, *extra
        )
    (gm,) = graphs
    return gm


def _attention_lines(text):
    return [l for l in text.splitlines() if '"torch.kashi.unified_attention"' in l]


def _ssa_operands(line):
    return re.search(r"\((.*?)\)", line).group(1).split(", ")


def _result(line):
    return line.split("=")[0].strip()


def _returned(text):
    (ret,) = (l for l in text.splitlines() if l.strip().startswith("return"))
    return ret.split()[1]


def _vllm_attention(q, k, v, name):
    dep = KV_UPDATE(k, v, name)
    out = torch.empty(6, 4).view(3, 2, 4)
    ATTENTION(q, k, v, out, name, kv_cache_dummy_dep=dep)
    return out.view(3, 8)


@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_functionalizes_vllm_attention():
    gm = _capture_attention(_vllm_attention)
    result = import_fx(gm)
    text = str(result.module)

    assert result.module.operation.verify()
    assert "unified_attention_with_output" not in text
    (line,) = _attention_lines(text)
    assert line.rstrip().endswith("-> !torch.vtensor<[3,2,4],f32>")
    kv_update = next(l for l in text.splitlines() if "unified_kv_cache_update" in l)
    # query, key, value, layer_name, kv_cache_dummy_dep
    operands = _ssa_operands(line)
    assert len(operands) == 5 and operands[-1] == _result(kv_update)
    assert re.search(rf"torch\.aten\.view {re.escape(_result(line))},", text)
    # The input graph is untouched.
    assert gm.graph.find_nodes(op="call_function", target=ATTENTION)


@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_removes_dead_attention_buffer():
    text = str(import_fx(_capture_attention(_vllm_attention)).module)

    # The empty/view that fed output are dead once attention returns its result.
    assert "torch.aten.empty.memory_format" not in text


def _unused_kv_update(q, k, v, name):
    KV_UPDATE(k, v, name)
    q.view(3, 8)  # dead ATen op
    return q


@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_keeps_unused_custom_ops():
    text = str(import_fx(_capture_attention(_unused_kv_update)).module)

    # The KV-cache write is a side effect its schema does not declare.
    assert 'torch.operator "torch.vllm.unified_kv_cache_update"' in text
    assert "torch.aten.view" not in text


def _two_layers(q, k, v, name):
    a = torch.empty(3, 2, 4)
    ATTENTION(q, k, v, a, name)
    b = torch.empty(3, 2, 4)
    ATTENTION(a, k, v, b, name, kv_cache_dummy_dep=a)
    return b


@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_functionalizes_each_attention_call():
    text = str(import_fx(_capture_attention(_two_layers)).module)

    first, second = _attention_lines(text)
    operands = _ssa_operands(second)
    assert operands[0] == operands[-1] == _result(first)
    assert _returned(text) == _result(second)


def _output_as_dep(q, k, v, name):
    out = torch.empty(3, 2, 4)
    ATTENTION(q, k, v, out, name, kv_cache_dummy_dep=out)
    return out


@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_functionalizes_attention_with_output_as_dep():
    text = str(import_fx(_capture_attention(_output_as_dep)).module)

    (line,) = _attention_lines(text)
    empty = next(l for l in text.splitlines() if "torch.aten.empty.memory_format" in l)
    # The dependency reads the buffer before the write; the result is returned.
    assert _ssa_operands(line)[-1] == _result(empty)
    assert _returned(text) == _result(line)


def _graph_input(q, k, v, name, buf):
    ATTENTION(q, k, v, buf, name)
    return buf


def _chunk_of_empty(q, k, v, name):
    out = torch.empty(6, 2, 4).chunk(2)[0]
    ATTENTION(q, k, v, out, name)
    return out


def _base_read_after(q, k, v, name):
    base = torch.empty(6, 4)
    ATTENTION(q, k, v, base.view(3, 2, 4), name)
    return base


def _wrong_shape(q, k, v, name):
    out = torch.empty(3, 8)
    ATTENTION(q, k, v, out, name)
    return out


def _strided(q, k, v, name):
    out = torch.ops.aten.transpose.int(torch.empty(2, 3, 4), 0, 1)
    ATTENTION(q, k, v, out, name)
    return out


def _scaled(q, k, v, name):
    out = torch.empty(3, 2, 4)
    ATTENTION(q, k, v, out, name, output_scale=q)
    return out


@pytest.mark.parametrize(
    "body, extra, match",
    [
        (_graph_input, (torch.empty(3, 2, 4),), "not a fresh buffer"),
        (_chunk_of_empty, (), "not a fresh buffer"),
        (_base_read_after, (), "aliases output"),
        (_wrong_shape, (), "shape"),
        (_strided, (), "contiguous"),
        (_scaled, (), "output_scale"),
    ],
    ids=["graph-input", "chunk", "aliased-base", "shape", "strided", "scaled"],
)
@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_rejects_unsafe_attention(body, extra, match):
    gm = _capture_attention(body, *extra)
    with pytest.raises(NotImplementedError, match=match):
        import_fx(gm)


# --- vLLM GDN attention (CPU and Qwen) is imported in functional form. -------

GDN_OPS = ["cpu_gdn_attention_core", "qwen_gdn_attention_core"]


def _capture_gdn(op_name, body, *extra, dynamic=None):
    """Capture ``body(op, qkv, b, a, layer_name, *extra)``."""
    op = getattr(torch.ops.vllm, op_name)
    return _capture_attention(lambda *args: body(op, *args), *extra, dynamic=dynamic)


def _gdn_lines(text):
    return [l for l in text.splitlines() if "gdn_attention_core" in l]


def _gdn(op, qkv, b, a, name):
    out = torch.zeros((qkv.size(0), 2, 5), dtype=qkv.dtype, device=qkv.device)
    op(qkv, b, a, out, name)
    return out.view(-1, 10)


@pytest.mark.parametrize("op_name", GDN_OPS)
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_functionalizes_gdn_attention(op_name, dynamic):
    gm = _capture_gdn(op_name, _gdn, dynamic=dynamic)
    result = import_fx(gm)
    text = str(result.module)

    assert result.module.operation.verify()
    (line,) = _gdn_lines(text)
    assert f'"torch.kashi.{op_name}"' in line
    rows = "?" if dynamic else "3"
    assert line.rstrip().endswith(f"-> !torch.vtensor<[{rows},2,5],f32>")
    # mixed_qkv, b, a, size, zeroed, layer_name
    size, zeroed = _ssa_operands(line)[3:5]
    assert len(_ssa_operands(line)) == 6
    assert re.search(rf"{re.escape(size)} = torch\.prim\.ListConstruct", text)
    assert f"{zeroed} = torch.constant.bool true" in text
    assert re.search(rf"torch\.aten\.view {re.escape(_result(line))},", text)
    # The zeros that fed core_attn_out are dead once the op returns its result.
    assert "torch.aten.zeros" not in text
    # The input graph is untouched.
    assert gm.graph.find_nodes(
        op="call_function", target=getattr(torch.ops.vllm, op_name)
    )


def _gdn_empty(op, qkv, b, a, name):
    out = torch.empty(3, 2, 4)
    op(qkv, b, a, out, name)
    return out


@pytest.mark.parametrize("op_name", GDN_OPS)
@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_functionalizes_gdn_attention_into_empty_buffer(op_name):
    """vLLM's CUDA path leaves the buffer uninitialized; the op records that so
    ``rebuild_fx`` allocates the same way."""
    text = str(import_fx(_capture_gdn(op_name, _gdn_empty)).module)

    (line,) = _gdn_lines(text)
    assert f'"torch.kashi.{op_name}"' in line
    assert _returned(text) == _result(line)
    zeroed = _ssa_operands(line)[4]
    assert f"{zeroed} = torch.constant.bool false" in text
    assert "torch.aten.empty" not in text


def _two_gdn_layers(op, qkv, b, a, name):
    first = torch.zeros(3, 2, 4)
    op(qkv, b, a, first, name)
    second = torch.zeros(3, 2, 4)
    op(first, b, a, second, name)
    return second


@pytest.mark.parametrize("op_name", GDN_OPS)
@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_functionalizes_each_gdn_call(op_name):
    text = str(import_fx(_capture_gdn(op_name, _two_gdn_layers)).module)

    first, second = _gdn_lines(text)
    assert _ssa_operands(second)[0] == _result(first)
    assert _returned(text) == _result(second)


def _unused_gdn(op, qkv, b, a, name):
    op(qkv, b, a, torch.zeros(3, 2, 4), name)
    return qkv


@pytest.mark.parametrize("op_name", GDN_OPS)
@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_keeps_unused_gdn_call(op_name):
    text = str(import_fx(_capture_gdn(op_name, _unused_gdn)).module)

    # The op also updates the layer's recurrent state.
    (line,) = _gdn_lines(text)
    assert f'"torch.kashi.{op_name}"' in line


def _gdn_graph_input(op, qkv, b, a, name, buf):
    op(qkv, b, a, buf, name)
    return buf


def _gdn_view(op, qkv, b, a, name):
    base = torch.zeros(6, 4)
    op(qkv, b, a, base.view(3, 2, 4), name)
    return base


def _gdn_reused_buffer(op, qkv, b, a, name):
    out = torch.zeros(3, 2, 4)
    op(qkv, b, a, out, name)
    op(qkv, b, a, out, name)
    return out


def _gdn_alias_before(op, qkv, b, a, name):
    out = torch.zeros(3, 2, 4)
    alias = out.view(6, 4)
    op(qkv, b, a, out, name)
    return alias


def _gdn_wrong_dtype(op, qkv, b, a, name):
    out = torch.zeros(3, 2, 4, dtype=torch.float64)
    op(qkv, b, a, out, name)
    return out


def _gdn_wrong_device(op, qkv, b, a, name):
    out = torch.zeros(3, 2, 4, device="meta")
    op(qkv, b, a, out, name)
    return out


@pytest.mark.parametrize("op_name", GDN_OPS)
@pytest.mark.parametrize(
    "body, extra, match",
    [
        (_gdn_graph_input, (torch.zeros(3, 2, 4),), "not a fresh zeros"),
        (_gdn_view, (), "not a fresh zeros"),
        (_gdn_reused_buffer, (), "not a fresh zeros"),
        (_gdn_alias_before, (), "used before the call"),
        (_gdn_wrong_dtype, (), "dtype or device"),
        (_gdn_wrong_device, (), "dtype or device"),
    ],
    ids=["graph-input", "view", "reused", "alias", "dtype", "device"],
)
@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_rejects_unsafe_gdn_attention(op_name, body, extra, match):
    gm = _capture_gdn(op_name, body, *extra)
    with pytest.raises(NotImplementedError, match=match):
        import_fx(gm)


def _qwen_gdn_aiter(op, qkvz, ba, unused, name):
    out, z = torch.empty(3, 2, 4), torch.empty(3, 2, 4)
    op(qkvz, ba, z, out, layer_name=name, use_aiter=True)
    return out, z


@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_keeps_aiter_qwen_gdn_attention():
    """With ``use_aiter`` the op writes two buffers. It is not functionalized,
    and is rebuilt as the same call."""
    gm = _capture_gdn("qwen_gdn_attention_core", _qwen_gdn_aiter)
    result = import_fx(gm)
    assert result.module.operation.verify()
    (line,) = _gdn_lines(str(result.module))
    assert '"torch.vllm.qwen_gdn_attention_core"' in line
    assert line.rstrip().endswith("-> ()")

    rebuilt = rebuild_fx(result.module, result.out_spec)
    (gdn,) = rebuilt.graph.find_nodes(
        op="call_function", target=torch.ops.vllm.qwen_gdn_attention_core.default
    )
    _, _, z, out, _, use_aiter = gdn.args
    assert use_aiter is True
    empty = torch.ops.aten.empty.memory_format
    assert z is not out and z.target is out.target is empty
    (output,) = rebuilt.graph.find_nodes(op="output")
    assert tuple(output.args[0]) == (out, z)


# --- vLLM silu_and_mul is imported in functional form. ----------------------

SILU_AND_MUL = torch.ops._C.silu_and_mul


def _capture(body, *inputs, dynamic=None):
    """Capture ``body(*inputs)`` with Dynamo without running it."""
    return _capture_attention(
        lambda q, k, v, name, *args: body(*args), *inputs, dynamic=dynamic
    )


def _silu_empty(x):
    out = torch.empty((x.size(0), 4), dtype=x.dtype, device=x.device)
    SILU_AND_MUL(out, x)
    return out


def _silu_new_empty(x):
    out = torch.ops.aten.new_empty.default(x, [x.size(0), 4])
    SILU_AND_MUL(out, x)
    return out


@pytest.mark.parametrize("body", [_silu_empty, _silu_new_empty])
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_functionalizes_silu_and_mul(body, dynamic):
    gm = _capture(body, torch.randn(3, 8), dynamic=dynamic)
    result = import_fx(gm)
    text = str(result.module)

    assert result.module.operation.verify()
    assert "_C.silu_and_mul" not in text
    (line,) = (l for l in text.splitlines() if '"torch.kashi.silu_and_mul"' in l)
    rows = "?" if dynamic else "3"
    assert line.rstrip().endswith(f"-> !torch.vtensor<[{rows},4],f32>")
    # input, size
    _, size = _ssa_operands(line)
    assert re.search(rf"{re.escape(size)} = torch\.prim\.ListConstruct", text)
    assert _returned(text) == _result(line)
    # The buffer is dead once the op returns its result.
    assert "torch.aten.empty" not in text and "torch.aten.new_empty" not in text
    # The input graph is untouched.
    assert gm.graph.find_nodes(op="call_function", target=SILU_AND_MUL)


def _silu_graph_input(x, buf):
    SILU_AND_MUL(buf, x)
    return buf


def _silu_view(x):
    base = torch.empty(12)
    SILU_AND_MUL(base.view(3, 4), x)
    return base


def _silu_used_before(x):
    out = torch.empty(3, 4)
    alias = out.view(12)
    SILU_AND_MUL(out, x)
    return alias


def _silu_wrong_dtype(x):
    out = torch.empty(3, 4, dtype=torch.float64)
    SILU_AND_MUL(out, x)
    return out


@pytest.mark.parametrize(
    "body, extra, match",
    [
        (_silu_graph_input, (torch.empty(3, 4),), "not a fresh"),
        (_silu_view, (), "not a fresh"),
        (_silu_used_before, (), "used before the call"),
        (_silu_wrong_dtype, (), "dtype or device"),
    ],
    ids=["graph-input", "view", "used-before", "dtype"],
)
@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_rejects_unsafe_silu_and_mul(body, extra, match):
    gm = _capture(body, torch.randn(3, 8), *extra)
    with pytest.raises(NotImplementedError, match=match):
        import_fx(gm)


# --- vLLM mrope, which rotates its inputs in place, is imported in functional
# form. ----------------------------------------------------------------------

MROPE = torch.ops.vllm.mrope
# head_size, rotary_dim, mrope_section (t, h, w), mrope_interleaved, is_neox_style
MROPE_CONFIG = (8, 8, 2, 1, 1, True, True)


def _mrope_inputs():
    positions = torch.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 4]])
    return positions, torch.randn(3, 16), torch.randn(3, 8), torch.randn(32, 8)


def _mrope_lines(text):
    return [l for l in text.splitlines() if '"torch.kashi.mrope"' in l]


def _mrope(positions, q, k, cache):
    q, k = q * 2, k * 2
    before = q + 1
    q_shape, k_shape = q.shape, k.shape
    MROPE(positions, q, k, cache, *MROPE_CONFIG)
    return before, q.reshape(q_shape), k.reshape(k_shape)


@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_functionalizes_mrope(dynamic):
    gm = _capture(_mrope, *_mrope_inputs(), dynamic=dynamic)
    result = import_fx(gm)
    text = str(result.module)

    assert result.module.operation.verify()
    assert '"torch.vllm.mrope"' not in text
    (line,) = _mrope_lines(text)
    query, key = ("?,?", "?,?") if dynamic else ("3,16", "3,8")
    assert line.rstrip().endswith(
        f"-> (!torch.vtensor<[{query}],f32>, !torch.vtensor<[{key}],f32>)"
    )
    operands = _ssa_operands(line)
    assert len(operands) == 11
    results = _result(line).removesuffix(":2")
    reshapes = [l for l in text.splitlines() if "torch.aten.reshape" in l]
    assert [l.split("torch.aten.reshape ")[1].split(",")[0] for l in reshapes] == [
        f"{results}#0",
        f"{results}#1",
    ]
    # The read before the call still sees the unrotated query.
    (add,) = (l for l in text.splitlines() if "torch.aten.add.Scalar" in l)
    assert f"torch.aten.add.Scalar {operands[1]}," in add
    # The input graph is untouched.
    assert gm.graph.find_nodes(op="call_function", target=MROPE)


def _mrope_unused(positions, q, k, cache):
    MROPE(positions, q * 2, k * 2, cache, *MROPE_CONFIG)
    return q


def _mrope_query_only(positions, q, k, cache):
    q = q * 2
    MROPE(positions, q, k * 2, cache, *MROPE_CONFIG)
    return q


@pytest.mark.parametrize("body", [_mrope_unused, _mrope_query_only])
@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_keeps_mrope_with_unused_results(body):
    text = str(import_fx(_capture(body, *_mrope_inputs())).module)

    (line,) = _mrope_lines(text)
    assert _result(line).endswith(":2")


def _mrope_graph_input(positions, q, k, cache):
    MROPE(positions, q, k * 2, cache, *MROPE_CONFIG)
    return q


def _mrope_noop_to(positions, q, k, cache):
    q = q.to(q.dtype)
    MROPE(positions, q, k * 2, cache, *MROPE_CONFIG)
    return q


def _mrope_reshaped_input(positions, q, k, cache):
    q = q.reshape(3, 16)
    MROPE(positions, q, k * 2, cache, *MROPE_CONFIG)
    return q


def _mrope_same_query_and_key(positions, q, k, cache):
    q = q * 2
    MROPE(positions, q, q, cache, *MROPE_CONFIG)
    return q


def _mrope_split(positions, q, k, cache):
    """As in vLLM's attention without query/key norms."""
    query, key = (q * 2).split([8, 8], dim=-1)
    MROPE(positions, query, key, cache, *MROPE_CONFIG)
    return query, key


def _mrope_chunk_views(positions, q, k, cache):
    query, key = (q * 2).chunk(2, dim=-1)
    query, key = query.view(-1, 8), key.view(-1, 8)
    MROPE(positions, query, key, cache, *MROPE_CONFIG)
    return query, key


@pytest.mark.parametrize("body", [_mrope_split, _mrope_chunk_views])
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_keeps_mrope_of_split_pieces(body, dynamic):
    """Different pieces of one split: the call is not functionalized, and is
    rebuilt as the same call."""
    result = import_fx(_capture(body, *_mrope_inputs(), dynamic=dynamic))
    text = str(result.module)

    assert result.module.operation.verify()
    assert not _mrope_lines(text)
    (line,) = (l for l in text.splitlines() if '"torch.vllm.mrope"' in l)
    assert line.rstrip().endswith("-> ()")

    rebuilt = rebuild_fx(result.module, result.out_spec)
    (mrope,) = rebuilt.graph.find_nodes(op="call_function", target=MROPE.default)
    (output,) = rebuilt.graph.find_nodes(op="output")
    assert tuple(output.args[0]) == mrope.args[1:3]


def _mrope_same_split_piece(positions, q, k, cache):
    piece, _ = (q * 2).split([8, 8], dim=-1)
    query, key = piece.view(3, 8), piece.view(-1, 8)
    MROPE(positions, query, key, cache, *MROPE_CONFIG)
    return query, key


def _mrope_one_split_piece(positions, q, k, cache):
    base = q * 2
    query, _ = base.split([8, 8], dim=-1)
    MROPE(positions, query, k * 2, cache, *MROPE_CONFIG)
    return query, base + 1


def _mrope_different_splits(positions, q, k, cache):
    base = q * 2
    query, _ = base.split([8, 8], dim=-1)
    _, key = base.split([8, 8], dim=-1)
    MROPE(positions, query, key, cache, *MROPE_CONFIG)
    return query, key


def _mrope_base_read_after(positions, q, k, cache):
    base = q * 2
    MROPE(positions, base.view(3, 16), k * 2, cache, *MROPE_CONFIG)
    return base + 1


def _mrope_type_as_base_read_after(positions, q, k, cache):
    base = q * 2
    query = torch.ops.aten.type_as.default(base, base)
    MROPE(positions, query, k * 2, cache, *MROPE_CONFIG)
    return query, base


def _mrope_unsafe_split_base_read_after(positions, q, k, cache):
    base = q * 2
    (query,) = torch.ops.aten.unsafe_split.Tensor(base, 3, 0)
    MROPE(positions, query, k * 2, cache, *MROPE_CONFIG)
    return query, base


@pytest.mark.parametrize(
    "body, match",
    [
        (_mrope_graph_input, "graph input"),
        (_mrope_type_as_base_read_after, "alias"),
        (_mrope_unsafe_split_base_read_after, "alias"),
        (_mrope_noop_to, "graph input"),
        (_mrope_reshaped_input, "graph input"),
        (_mrope_same_query_and_key, "shares storage"),
        (_mrope_same_split_piece, "shares storage"),
        (_mrope_different_splits, "shares storage"),
        (_mrope_one_split_piece, "alias"),
        (_mrope_base_read_after, "alias"),
    ],
)
@pytest.mark.usefixtures("isolated_dynamo")
def test_import_fx_rejects_unsafe_mrope(body, match):
    gm = _capture(body, *_mrope_inputs())
    with pytest.raises(NotImplementedError, match=match):
        import_fx(gm)
