import operator
import re

import pytest
import torch
import vllm.model_executor.layers.attention.attention  # noqa: F401 (torch.ops.vllm)
from kashi.importer import import_fx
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


def test_import_fx_custom_ops_and_opaque_inputs():
    gm, _ = _captured_ops_model()

    result = import_fx(gm)
    text = str(result.module)

    assert result.module.operation.verify()
    assert _main_signature(text).count("!torch.any") == 2
    assert 'torch.operator "torch.kashi_test.scale"' in text
    write = next(l for l in text.splitlines() if '"torch.kashi_test.write"' in l)
    assert write.rstrip().endswith("-> ()")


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

    torch._dynamo.reset()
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
    return re.search(r"\((.*?)\)\s*:", line).group(1).split(", ")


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


def test_import_fx_removes_dead_attention_buffer():
    text = str(import_fx(_capture_attention(_vllm_attention)).module)

    # The empty/view that fed output are dead once attention returns its result.
    assert "torch.aten.empty.memory_format" not in text


def _unused_kv_update(q, k, v, name):
    KV_UPDATE(k, v, name)
    q.view(3, 8)  # dead ATen op
    return q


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
def test_import_fx_rejects_unsafe_attention(body, extra, match):
    gm = _capture_attention(body, *extra)
    with pytest.raises(NotImplementedError, match=match):
        import_fx(gm)


# --- vLLM CPU GDN attention is imported in functional form. -----------------

GDN = torch.ops.vllm.cpu_gdn_attention_core


def _gdn_lines(text):
    return [l for l in text.splitlines() if "cpu_gdn_attention_core" in l]


def _gdn(qkv, b, a, name):
    out = torch.zeros((qkv.size(0), 2, 5), dtype=qkv.dtype, device=qkv.device)
    GDN(qkv, b, a, out, name)
    return out.view(-1, 10)


@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_import_fx_functionalizes_cpu_gdn_attention(dynamic):
    gm = _capture_attention(_gdn, dynamic=dynamic)
    result = import_fx(gm)
    text = str(result.module)

    assert result.module.operation.verify()
    (line,) = _gdn_lines(text)
    assert '"torch.kashi.cpu_gdn_attention_core"' in line
    rows = "?" if dynamic else "3"
    assert line.rstrip().endswith(f"-> !torch.vtensor<[{rows},2,5],f32>")
    # mixed_qkv, b, a, size, layer_name
    size = _ssa_operands(line)[3]
    assert len(_ssa_operands(line)) == 5
    assert re.search(rf"{re.escape(size)} = torch\.prim\.ListConstruct", text)
    assert re.search(rf"torch\.aten\.view {re.escape(_result(line))},", text)
    # The zeros that fed core_attn_out are dead once the op returns its result.
    assert "torch.aten.zeros" not in text
    # The input graph is untouched.
    assert gm.graph.find_nodes(op="call_function", target=GDN)


def _two_gdn_layers(qkv, b, a, name):
    first = torch.zeros(3, 2, 4)
    GDN(qkv, b, a, first, name)
    second = torch.zeros(3, 2, 4)
    GDN(first, b, a, second, name)
    return second


def test_import_fx_functionalizes_each_cpu_gdn_call():
    text = str(import_fx(_capture_attention(_two_gdn_layers)).module)

    first, second = _gdn_lines(text)
    assert _ssa_operands(second)[0] == _result(first)
    assert _returned(text) == _result(second)


def _unused_gdn(qkv, b, a, name):
    GDN(qkv, b, a, torch.zeros(3, 2, 4), name)
    return qkv


def test_import_fx_keeps_unused_cpu_gdn_call():
    text = str(import_fx(_capture_attention(_unused_gdn)).module)

    # The op also updates the layer's recurrent state.
    (line,) = _gdn_lines(text)
    assert '"torch.kashi.cpu_gdn_attention_core"' in line


def _gdn_graph_input(qkv, b, a, name, buf):
    GDN(qkv, b, a, buf, name)
    return buf


def _gdn_empty(qkv, b, a, name):
    out = torch.empty(3, 2, 4)
    GDN(qkv, b, a, out, name)
    return out


def _gdn_view(qkv, b, a, name):
    base = torch.zeros(6, 4)
    GDN(qkv, b, a, base.view(3, 2, 4), name)
    return base


def _gdn_reused_buffer(qkv, b, a, name):
    out = torch.zeros(3, 2, 4)
    GDN(qkv, b, a, out, name)
    GDN(qkv, b, a, out, name)
    return out


def _gdn_alias_before(qkv, b, a, name):
    out = torch.zeros(3, 2, 4)
    alias = out.view(6, 4)
    GDN(qkv, b, a, out, name)
    return alias


def _gdn_wrong_dtype(qkv, b, a, name):
    out = torch.zeros(3, 2, 4, dtype=torch.float64)
    GDN(qkv, b, a, out, name)
    return out


def _gdn_wrong_device(qkv, b, a, name):
    out = torch.zeros(3, 2, 4, device="meta")
    GDN(qkv, b, a, out, name)
    return out


@pytest.mark.parametrize(
    "body, extra, match",
    [
        (_gdn_graph_input, (torch.zeros(3, 2, 4),), "not a fresh zeros"),
        (_gdn_empty, (), "not a fresh zeros"),
        (_gdn_view, (), "not a fresh zeros"),
        (_gdn_reused_buffer, (), "not a fresh zeros"),
        (_gdn_alias_before, (), "used before the call"),
        (_gdn_wrong_dtype, (), "dtype or device"),
        (_gdn_wrong_device, (), "dtype or device"),
    ],
    ids=["graph-input", "empty", "view", "reused", "alias", "dtype", "device"],
)
def test_import_fx_rejects_unsafe_cpu_gdn_attention(body, extra, match):
    gm = _capture_attention(body, *extra)
    with pytest.raises(NotImplementedError, match=match):
        import_fx(gm)
