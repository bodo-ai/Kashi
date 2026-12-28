import operator
from types import SimpleNamespace

import pytest
import torch
import vllm._custom_ops
import vllm.model_executor.layers.attention.attention
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn
import vllm.model_executor.layers.rotary_embedding.mrope  # noqa: F401
from fx_test_utils import call_targets
from iree.compiler import ir
from kashi.mlir_to_fx import rebuild_fx
from torch.utils import _pytree as pytree
from vllm.forward_context import override_forward_context
from vllm.model_executor.layers.mamba.ops.cpu.gdn_attention import (
    cpu_gdn_attention_core,
    register_cpu_gdn_attention_ops,
)

register_cpu_gdn_attention_ops()


def _parse(body: str) -> ir.Module:
    with ir.Context():
        return ir.Module.parse(body)


def _call_nodes(gm):
    return [n for n in gm.graph.nodes if n.op == "call_function"]


LINEAR = """
func.func @main(%arg0: !torch.vtensor<[2,4],f32>, %arg1: !torch.vtensor<[3,4],f32>, %arg2: !torch.vtensor<[3],f32>) -> !torch.vtensor<[2,3],f32> {
  %0 = torch.aten.linear %arg0, %arg1, %arg2 : !torch.vtensor<[2,4],f32>, !torch.vtensor<[3,4],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[2,3],f32>
  return %0 : !torch.vtensor<[2,3],f32>
}
"""

LINEAR_NO_BIAS = """
func.func @main(%arg0: !torch.vtensor<[2,4],f32>, %arg1: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[2,3],f32> {
  %none = torch.constant.none
  %0 = torch.aten.linear %arg0, %arg1, %none : !torch.vtensor<[2,4],f32>, !torch.vtensor<[3,4],f32>, !torch.none -> !torch.vtensor<[2,3],f32>
  return %0 : !torch.vtensor<[2,3],f32>
}
"""

EMBEDDING = """
func.func @main(%arg0: !torch.vtensor<[10,4],f32>, %arg1: !torch.vtensor<[3],si64>) -> !torch.vtensor<[3,4],f32> {
  %int-1 = torch.constant.int -1
  %false = torch.constant.bool false
  %false_0 = torch.constant.bool false
  %0 = torch.aten.embedding %arg0, %arg1, %int-1, %false, %false_0 : !torch.vtensor<[10,4],f32>, !torch.vtensor<[3],si64>, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}
"""

VIEW = """
func.func @main(%arg0: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[3,2],f32> {
  %int3 = torch.constant.int 3
  %int2 = torch.constant.int 2
  %0 = torch.prim.ListConstruct %int3, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.view %arg0, %0 : !torch.vtensor<[2,3],f32>, !torch.list<int> -> !torch.vtensor<[3,2],f32>
  return %1 : !torch.vtensor<[3,2],f32>
}
"""


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no-bias"])
def test_rebuild_linear(bias):
    gm = rebuild_fx(_parse(LINEAR if bias else LINEAR_NO_BIAS))

    assert call_targets(gm) == [torch.ops.aten.linear.default]
    x, w, b = torch.randn(2, 4), torch.randn(3, 4), torch.randn(3)
    if bias:
        torch.testing.assert_close(gm(x, w, b), torch.ops.aten.linear.default(x, w, b))
    else:
        torch.testing.assert_close(gm(x, w), torch.ops.aten.linear.default(x, w, None))


def test_rebuild_embedding():
    gm = rebuild_fx(_parse(EMBEDDING))

    (node,) = _call_nodes(gm)
    assert node.target is torch.ops.aten.embedding.default
    weight, indices = gm.graph.find_nodes(op="placeholder")
    assert node.args == (weight, indices, -1, False, False)
    w = torch.randn(10, 4)
    torch.testing.assert_close(gm(w, torch.tensor([1, 3, 5])), w[[1, 3, 5]])


def test_rebuild_view():
    gm = rebuild_fx(_parse(VIEW))

    (node,) = _call_nodes(gm)
    assert node.target is torch.ops.aten.view.default
    assert node.args[1] == [3, 2]
    assert gm(torch.randn(2, 3)).shape == (3, 2)


def test_rebuild_output_structure():
    module = _parse(VIEW)
    x = torch.randn(2, 3)

    assert isinstance(rebuild_fx(module)(x), torch.Tensor)
    out = rebuild_fx(module, pytree.tree_flatten((0,))[1])(x)
    assert isinstance(out, tuple) and len(out) == 1
    with pytest.raises(NotImplementedError, match="func.return"):
        rebuild_fx(module, pytree.tree_flatten((0, 0))[1])


REPEATED_AND_INPUT = """
func.func @main(%arg0: !torch.vtensor<[2,3],f32>) -> (!torch.vtensor<[6],f32>, !torch.vtensor<[6],f32>, !torch.vtensor<[2,3],f32>) {
  %int6 = torch.constant.int 6
  %0 = torch.prim.ListConstruct %int6 : (!torch.int) -> !torch.list<int>
  %1 = torch.aten.view %arg0, %0 : !torch.vtensor<[2,3],f32>, !torch.list<int> -> !torch.vtensor<[6],f32>
  return %1, %1, %arg0 : !torch.vtensor<[6],f32>, !torch.vtensor<[6],f32>, !torch.vtensor<[2,3],f32>
}
"""


def test_rebuild_repeated_and_input_outputs():
    gm = rebuild_fx(_parse(REPEATED_AND_INPUT))
    x = torch.randn(2, 3)

    out = gm(x)
    assert len(out) == 3
    assert out[0] is out[1]
    assert out[2] is x


UNUSED_OP = """
func.func @main(%arg0: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %int6 = torch.constant.int 6
  %0 = torch.prim.ListConstruct %int6 : (!torch.int) -> !torch.list<int>
  %1 = torch.aten.view %arg0, %0 : !torch.vtensor<[2,3],f32>, !torch.list<int> -> !torch.vtensor<[6],f32>
  return %arg0 : !torch.vtensor<[2,3],f32>
}
"""


def test_rebuild_keeps_unused_op():
    gm = rebuild_fx(_parse(UNUSED_OP))

    assert call_targets(gm) == [torch.ops.aten.view.default]


MULTI_RESULT = """
func.func @main(%arg0: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[],f32> {
  %none = torch.constant.none
  %false = torch.constant.bool false
  %0, %1 = torch.aten.var_mean.correction %arg0, %none, %none, %false : !torch.vtensor<[2,3],f32>, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[],f32>, !torch.vtensor<[],f32>
  return %0 : !torch.vtensor<[],f32>
}
"""

CUSTOM_OP = """
func.func @main(%arg0: !torch.vtensor<[2],f32>) -> !torch.vtensor<[2],f32> {
  %0 = torch.operator "aten.relu"(%arg0) : (!torch.vtensor<[2],f32>) -> !torch.vtensor<[2],f32>
  return %0 : !torch.vtensor<[2],f32>
}
"""

NON_TORCH_OP = """
func.func @main(%arg0: !torch.vtensor<[2],f32>) -> !torch.vtensor<[2],f32> {
  %c1 = arith.constant 1 : i64
  return %arg0 : !torch.vtensor<[2],f32>
}
"""

NON_TENSOR_ARG = """
func.func @main(%arg0: !torch.float) -> !torch.float {
  return %arg0 : !torch.float
}
"""


@pytest.mark.parametrize(
    "src, match",
    [
        (MULTI_RESULT, "torch.aten.var_mean.correction"),
        (CUSTOM_OP, "torch.operator"),
        (NON_TORCH_OP, "arith.constant"),
        (NON_TENSOR_ARG, "!torch.float"),
    ],
    ids=["multi-result", "torch.operator", "non-torch-op", "non-tensor-arg"],
)
def test_rebuild_rejects(src, match):
    with pytest.raises(NotImplementedError, match=match):
        rebuild_fx(_parse(src))


CHUNK = """
func.func @main(%arg0: !torch.vtensor<[2,6],f32>) -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>) {
  %int2 = torch.constant.int 2
  %int-1 = torch.constant.int -1
  %0 = torch.aten.chunk %arg0, %int2, %int-1 : !torch.vtensor<[2,6],f32>, !torch.int, !torch.int -> !torch.list<vtensor>
  %1:2 = torch.prim.ListUnpack %0 : !torch.list<vtensor> -> !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>
  return %1#0, %1#1 : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>
}
"""


def test_rebuild_chunk():
    gm = rebuild_fx(_parse(CHUNK))

    assert call_targets(gm) == [
        torch.ops.aten.chunk.default,
        operator.getitem,
        operator.getitem,
    ]
    x = torch.randn(2, 6)
    a, b = gm(x)
    torch.testing.assert_close((a, b), x.chunk(2, dim=-1))


def test_rebuild_ignores_unused_split_results_for_shorter_input():
    """Unused unpacked split elements must not index beyond a shorter result."""
    # FX import specializes ListUnpack to the example's chunk count, but
    # a dynamic input can have fewer chunks while the first is still valid.
    module = _parse("""
func.func @main(%arg0: !torch.vtensor<[1,?],f32>) -> !torch.vtensor<[1,?],f32> {
  %size = torch.constant.int 2
  %dim = torch.constant.int 1
  %chunks = torch.aten.split.Tensor %arg0, %size, %dim : !torch.vtensor<[1,?],f32>, !torch.int, !torch.int -> !torch.list<vtensor>
  %first, %unused = torch.prim.ListUnpack %chunks : !torch.list<vtensor> -> !torch.vtensor<[1,?],f32>, !torch.vtensor<[1,?],f32>
  return %first : !torch.vtensor<[1,?],f32>
}
""")
    x = torch.tensor([[3.0]])
    torch.testing.assert_close(rebuild_fx(module)(x), x.split(2, dim=1)[0])


UNPACK_LITERAL_LIST = """
func.func @main(%arg0: !torch.vtensor<[2],f32>) -> !torch.int {
  %int1 = torch.constant.int 1
  %0 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %1:2 = torch.prim.ListUnpack %0 : !torch.list<int> -> !torch.int, !torch.int
  return %1#0 : !torch.int
}
"""


def test_rebuild_rejects_unpack_of_literal_list():
    with pytest.raises(NotImplementedError, match="torch.prim.ListUnpack"):
        rebuild_fx(_parse(UNPACK_LITERAL_LIST))


def _empty(dtype="%int5", layout="%none", memory_format="%none"):
    types = {
        "%int5": "!torch.int",
        "%int99": "!torch.int",
        "%int0": "!torch.int",
        "%none": "!torch.none",
    }
    return f"""
func.func @main() -> !torch.vtensor<[2,3],f16> {{
  %int2 = torch.constant.int 2
  %int3 = torch.constant.int 3
  %0 = torch.prim.ListConstruct %int2, %int3 : (!torch.int, !torch.int) -> !torch.list<int>
  %int5 = torch.constant.int 5
  %int99 = torch.constant.int 99
  %int0 = torch.constant.int 0
  %none = torch.constant.none
  %cpu = torch.constant.device "cpu"
  %1 = torch.aten.empty.memory_format %0, {dtype}, {layout}, %cpu, %none, {memory_format} : !torch.list<int>, {types[dtype]}, {types[layout]}, !torch.Device, !torch.none, {types[memory_format]} -> !torch.vtensor<[2,3],f16>
  return %1 : !torch.vtensor<[2,3],f16>
}}
"""


def test_rebuild_empty_decodes_dtype_and_device():
    gm = rebuild_fx(_parse(_empty()))

    (node,) = _call_nodes(gm)
    assert node.target is torch.ops.aten.empty.memory_format
    assert node.args == ([2, 3],)
    assert node.kwargs["dtype"] is torch.float16
    assert node.kwargs["device"] == torch.device("cpu")
    out = gm()
    assert out.shape == (2, 3) and out.dtype == torch.float16


def test_rebuild_empty_decodes_memory_format():
    gm = rebuild_fx(_parse(_empty(memory_format="%int0")))
    result = gm()
    assert result.shape == (2, 3)
    assert result.is_contiguous()


@pytest.mark.parametrize(
    "operand, match",
    [
        ({"dtype": "%int99"}, "ScalarType"),
        ({"layout": "%int0"}, "layout"),
        ({"memory_format": "%int99"}, "memory_format"),
    ],
    ids=["unknown-dtype", "layout", "memory_format"],
)
def test_rebuild_rejects_bad_enum(operand, match):
    with pytest.raises(NotImplementedError, match=match):
        rebuild_fx(_parse(_empty(**operand)))


IDENTITY = """
func.func @main(%arg0: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  return %arg0 : !torch.vtensor<[2,3],f32>
}
"""


def _with_unparseable_op(name, num_operands):
    """The torch dialect parser rejects these ops; building them directly is
    the only way to reach rebuild_fx's guards against torch-mlir/PyTorch drift."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        module = ir.Module.parse(IDENTITY)
        block = module.body.operations[0].regions[0].blocks[0]
        (arg,) = block.arguments
        with ir.InsertionPoint(block.operations[0]):
            ir.Operation.create(name, results=[arg.type], operands=[arg] * num_operands)
    return module


@pytest.mark.parametrize(
    "name, num_operands, match",
    [
        ("torch.aten.view.bogus", 2, "no torch.ops.aten.view.bogus"),
        ("torch.aten.view", 1, "expected 2 operands, found 1"),
        ("torch.aten.name", 1, "no torch.ops.aten.name.default"),
    ],
    ids=["unknown-overload", "operand-count", "namespace-attribute"],
)
def test_rebuild_rejects_unresolvable_aten_op(name, num_operands, match):
    with pytest.raises(NotImplementedError, match=match):
        rebuild_fx(_with_unparseable_op(name, num_operands))


# --- Scalar/opaque arguments and torch.operator. -----------------------------

CUSTOM = """
func.func @main(%arg0: !torch.int, %arg1: !torch.vtensor<[?,4],f32>, %arg2: !torch.any, %arg3: !torch.any) -> (!torch.vtensor<[?,4],f32>, !torch.vtensor<[?,4],f32>) {
  %0 = torch.operator "torch.kashi_test.scale"(%arg1, %arg2) : (!torch.vtensor<[?,4],f32>, !torch.any) -> !torch.vtensor<[?,4],f32>
  %int4 = torch.constant.int 4
  %1 = torch.prim.ListConstruct %arg0, %int4 : (!torch.int, !torch.int) -> !torch.list<int>
  %int6 = torch.constant.int 6
  %none = torch.constant.none
  %cpu = torch.constant.device "cpu"
  %2 = torch.aten.empty.memory_format %1, %int6, %none, %cpu, %none, %none : !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.none, !torch.none -> !torch.vtensor<[?,4],f32>
  torch.operator "torch.kashi_test.write"(%arg1, %2, %arg3, %0) : (!torch.vtensor<[?,4],f32>, !torch.vtensor<[?,4],f32>, !torch.any, !torch.vtensor<[?,4],f32>) -> ()
  return %2, %0 : !torch.vtensor<[?,4],f32>, !torch.vtensor<[?,4],f32>
}
"""


@pytest.fixture
def test_ops():
    import kashi_test_ops

    return kashi_test_ops


def test_rebuild_scalar_and_opaque_arguments(test_ops):
    gm = rebuild_fx(_parse(CUSTOM))

    placeholders = gm.graph.find_nodes(op="placeholder")
    assert len(placeholders) == 4
    (empty,) = gm.graph.find_nodes(
        op="call_function", target=torch.ops.aten.empty.memory_format
    )
    assert empty.args[0] == [placeholders[0], 4]


def test_rebuild_custom_operator(test_ops):
    gm = rebuild_fx(_parse(CUSTOM))

    scale, empty, write = _call_nodes(gm)
    assert [scale.target, empty.target, write.target] == [
        torch.ops.kashi_test.scale.default,
        torch.ops.aten.empty.memory_format,
        torch.ops.kashi_test.write.default,
    ]
    x, tag_a, tag_b = (gm.graph.find_nodes(op="placeholder")[i] for i in (1, 2, 3))
    assert scale.args == (x, tag_a)
    assert write.args == (x, empty, tag_b)
    assert write.kwargs == {"dep": scale}


def test_rebuild_zero_result_operator_runs_once(test_ops):
    gm = rebuild_fx(_parse(CUSTOM))
    x = torch.randn(3, 4)

    out, d = gm(3, x, test_ops.Tag(2.0), test_ops.Tag(3.0))

    assert call_targets(gm).count(torch.ops.kashi_test.write.default) == 1
    torch.testing.assert_close(out, x + 3.0)
    torch.testing.assert_close(d, x * 2.0)


def test_rebuild_custom_operator_with_string_argument():
    """Rebuilt custom operators receive their original string constants."""
    # Qwen3 custom ops can carry layer names as string constants.
    module = _parse("""
func.func @main(%arg0: !torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32> {
  %mode = torch.constant.str "tanh"
  %0 = torch.operator "torch.aten.gelu"(%arg0, %mode) : (!torch.vtensor<[3],f32>, !torch.str) -> !torch.vtensor<[3],f32>
  return %0 : !torch.vtensor<[3],f32>
}
""")
    x = torch.tensor([-1.0, 0.5, 2.0])
    torch.testing.assert_close(
        rebuild_fx(module)(x), torch.nn.functional.gelu(x, approximate="tanh")
    )


def test_rebuild_multi_result_custom_operator():
    """Native tuple results retain their order and feed independent consumers."""
    module = _parse("""
func.func @main(%arg0: !torch.vtensor<[2,4],f32>) -> (!torch.vtensor<[2,2],si64>, !torch.vtensor<[2,2],f32>) {
  %k = torch.constant.int 2
  %dim = torch.constant.int -1
  %true = torch.constant.bool true
  %values, %indices = torch.operator "torch.aten.topk"(%arg0, %k, %dim, %true, %true) : (!torch.vtensor<[2,4],f32>, !torch.int, !torch.int, !torch.bool, !torch.bool) -> (!torch.vtensor<[2,2],f32>, !torch.vtensor<[2,2],si64>)
  %alpha = torch.constant.int 1
  %doubled = torch.aten.add.Tensor %values, %values, %alpha : !torch.vtensor<[2,2],f32>, !torch.vtensor<[2,2],f32>, !torch.int -> !torch.vtensor<[2,2],f32>
  return %indices, %doubled : !torch.vtensor<[2,2],si64>, !torch.vtensor<[2,2],f32>
}
""")
    rebuilt = rebuild_fx(module)
    indices, doubled = rebuilt(
        torch.tensor([[1.0, -2.0, 7.0, 3.0], [6.0, 2.0, 4.0, 0.0]])
    )
    torch.testing.assert_close(indices, torch.tensor([[2, 3], [0, 2]]))
    torch.testing.assert_close(doubled, torch.tensor([[14.0, 6.0], [12.0, 8.0]]))
    assert call_targets(rebuilt).count(torch.ops.aten.topk.default) == 1


def _with_operator(name):
    return _parse(f"""
func.func @main(%arg0: !torch.vtensor<[2],f32>, %arg1: !torch.any) -> !torch.vtensor<[2],f32> {{
  %0 = torch.operator "{name}"(%arg0, %arg1) : (!torch.vtensor<[2],f32>, !torch.any) -> !torch.vtensor<[2],f32>
  return %0 : !torch.vtensor<[2],f32>
}}
""")


@pytest.mark.parametrize(
    "name, match",
    [
        ("torch.kashi_test.missing", "no torch.ops.kashi_test.missing.default"),
        ("torch.no_such_ns.op", "no torch.ops.no_such_ns.op.default"),
        ("torch.kashi_test.scale.bogus", "no torch.ops.kashi_test.scale.bogus"),
    ],
    ids=["unknown-op", "unknown-namespace", "unknown-overload"],
)
def test_rebuild_rejects_unresolvable_operator(test_ops, name, match):
    with pytest.raises(
        NotImplementedError, match=rf"Unsupported MLIR op torch\.operator.*{match}"
    ):
        rebuild_fx(_with_operator(name))


# --- kashi.unified_attention expands to vLLM attention. ---------------------

ATTENTION = """
func.func @main(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[3,2,4],f32>, %arg2: !torch.vtensor<[3,2,4],f32>, %arg3: !torch.any, %arg4: !torch.vtensor<[0],f32>) -> !torch.vtensor<[3,2,4],f32> {
  %0 = torch.operator "torch.kashi.unified_attention"(%arg0, %arg1, %arg2, %arg3, %arg4) : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[3,2,4],f32>, !torch.vtensor<[3,2,4],f32>, !torch.any, !torch.vtensor<[0],f32>) -> !torch.vtensor<[3,2,4],f32>
  return %0 : !torch.vtensor<[3,2,4],f32>
}
"""


def test_rebuild_expands_unified_attention():
    gm = rebuild_fx(_parse(ATTENTION))

    query, key, value, layer_name, dep = gm.graph.find_nodes(op="placeholder")
    empty, attention = _call_nodes(gm)
    assert (empty.target, empty.args, empty.kwargs) == (
        torch.ops.aten.empty_like.default,
        (query,),
        {"memory_format": torch.contiguous_format},
    )
    assert (attention.target, attention.args, attention.kwargs) == (
        torch.ops.vllm.unified_attention_with_output.default,
        (query, key, value, empty, layer_name),
        {"kv_cache_dummy_dep": dep},
    )
    (output,) = gm.graph.find_nodes(op="output")
    assert output.args[0] is empty


def test_rebuild_unified_attention_requires_one_result():
    src = ATTENTION.replace("%0 = torch.operator", "torch.operator").replace(
        "!torch.vtensor<[0],f32>) -> !torch.vtensor<[3,2,4],f32>\n  return %0",
        "!torch.vtensor<[0],f32>) -> ()\n  return %arg0",
    )
    with pytest.raises(NotImplementedError, match="expected 1 result .*found 0"):
        rebuild_fx(_parse(src))


# --- kashi GDN attention (CPU and Qwen) expands to the vLLM op. -------------

GDN_OPS = ["cpu_gdn_attention_core", "qwen_gdn_attention_core"]

GDN = """
func.func @main(%arg0: !torch.vtensor<[?,10],f16>, %arg1: !torch.vtensor<[?,2],f16>, %arg2: !torch.vtensor<[?,2],f16>, %arg3: !torch.any, %arg4: !torch.int) -> !torch.vtensor<[?,2,5],f16> {
  %int2 = torch.constant.int 2
  %int5 = torch.constant.int 5
  %true = torch.constant.bool true
  %0 = torch.prim.ListConstruct %arg4, %int2, %int5 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.operator "torch.kashi.cpu_gdn_attention_core"(%arg0, %arg1, %arg2, %0, %true, %arg3) : (!torch.vtensor<[?,10],f16>, !torch.vtensor<[?,2],f16>, !torch.vtensor<[?,2],f16>, !torch.list<int>, !torch.bool, !torch.any) -> !torch.vtensor<[?,2,5],f16>
  return %1 : !torch.vtensor<[?,2,5],f16>
}
"""


@pytest.mark.parametrize("op_name", GDN_OPS)
def test_rebuild_expands_gdn_attention(op_name):
    gm = rebuild_fx(_parse(GDN.replace("cpu_gdn_attention_core", op_name)))

    qkv, b, a, layer_name, rows = gm.graph.find_nodes(op="placeholder")
    zeros, gdn = _call_nodes(gm)
    assert (zeros.target, zeros.args, zeros.kwargs) == (
        torch.ops.aten.new_zeros.default,
        (qkv, [rows, 2, 5]),
        {},
    )
    assert (gdn.target, gdn.args, gdn.kwargs) == (
        getattr(torch.ops.vllm, op_name).default,
        (qkv, b, a, zeros, layer_name),
        {},
    )
    (output,) = gm.graph.find_nodes(op="output")
    assert output.args[0] is zeros


@pytest.mark.parametrize("op_name", GDN_OPS)
def test_rebuild_expands_gdn_attention_into_empty_buffer(op_name):
    """A call that wrote an uninitialized buffer (vLLM's CUDA path) gets one
    again."""
    src = GDN.replace("cpu_gdn_attention_core", op_name)
    src = src.replace("torch.constant.bool true", "torch.constant.bool false")
    gm = rebuild_fx(_parse(src))

    qkv, b, a, layer_name, rows = gm.graph.find_nodes(op="placeholder")
    empty, gdn = _call_nodes(gm)
    assert (empty.target, empty.args, empty.kwargs) == (
        torch.ops.aten.new_empty.default,
        (qkv, [rows, 2, 5]),
        {},
    )
    assert gdn.args == (qkv, b, a, empty, layer_name)
    (output,) = gm.graph.find_nodes(op="output")
    assert output.args[0] is empty


def test_rebuild_gdn_attention_requires_constant_bool_zeroed():
    src = GDN.replace("%0, %true, %arg3)", "%0, %int2, %arg3)").replace(
        "!torch.list<int>, !torch.bool, !torch.any)",
        "!torch.list<int>, !torch.int, !torch.any)",
    )
    with pytest.raises(NotImplementedError, match="zeroed must be a constant bool"):
        rebuild_fx(_parse(src))


def test_rebuilt_cpu_gdn_attention_returns_zeros_when_kernel_skips_write():
    """vLLM's kernel returns without writing when there is no attention
    metadata (profiling), so the buffer's initial zeros are the result."""
    gm = rebuild_fx(_parse(GDN))
    qkv = torch.ones(3, 10, dtype=torch.float16)
    b = a = torch.ones(3, 2, dtype=torch.float16)
    context = SimpleNamespace(
        no_compile_layers={"layer.0": object()}, attn_metadata=None
    )

    # vLLM registers this operator for the active platform, which is CUDA on a
    # GPU host even though this test exercises CPU tensors. Keep the temporary
    # CPU registration alive only for this test and use vLLM's real kernel.
    cpu_impl = torch.library.Library("vllm", "IMPL", "CPU")
    if not torch._C._dispatch_has_kernel_for_dispatch_key(
        "vllm::cpu_gdn_attention_core", "CPU"
    ):
        cpu_impl.impl("cpu_gdn_attention_core", cpu_gdn_attention_core)

    with override_forward_context(context):
        result = gm(qkv, b, a, "layer.0", 3)

    expected = torch.zeros(3, 2, 5, dtype=torch.float16)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_rebuilt_qwen_gdn_attention_returns_zeros_when_kernel_skips_write():
    """As above, for the op registered on GPUs. The stand-in layer writes
    nothing: the real early return also warms up the layer's kernels."""
    gm = rebuild_fx(
        _parse(GDN.replace("cpu_gdn_attention_core", "qwen_gdn_attention_core"))
    )
    qkv = torch.ones(3, 10, dtype=torch.float16, device="cuda")
    b = a = torch.ones(3, 2, dtype=torch.float16, device="cuda")
    calls = []
    layer = SimpleNamespace(_forward_core=lambda **kwargs: calls.append(kwargs))
    context = SimpleNamespace(no_compile_layers={"layer.0": layer}, attn_metadata=None)

    with override_forward_context(context):
        result = gm(qkv, b, a, "layer.0", 3)

    assert len(calls) == 1
    expected = torch.zeros(3, 2, 5, dtype=torch.float16, device="cuda")
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("op_name", GDN_OPS)
def test_rebuild_gdn_attention_requires_one_result(op_name):
    src = GDN.replace("cpu_gdn_attention_core", op_name)
    src = src.replace("%1 = torch.operator", "torch.operator").replace(
        "!torch.any) -> !torch.vtensor<[?,2,5],f16>\n  return %1 : "
        "!torch.vtensor<[?,2,5],f16>",
        "!torch.any) -> ()\n  return %arg0 : !torch.vtensor<[?,10],f16>",
    )
    src = src.replace(
        "%arg4: !torch.int) -> !torch.vtensor<[?,2,5],f16>",
        "%arg4: !torch.int) -> !torch.vtensor<[?,10],f16>",
    )
    with pytest.raises(NotImplementedError, match="expected 1 result .*found 0"):
        rebuild_fx(_parse(src))


# --- kashi.silu_and_mul expands to vLLM's op. -------------------------------

SILU_AND_MUL = """
func.func @main(%arg0: !torch.vtensor<[?,8],f32>, %arg1: !torch.int) -> !torch.vtensor<[?,4],f32> {
  %int4 = torch.constant.int 4
  %0 = torch.prim.ListConstruct %arg1, %int4 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.operator "torch.kashi.silu_and_mul"(%arg0, %0) : (!torch.vtensor<[?,8],f32>, !torch.list<int>) -> !torch.vtensor<[?,4],f32>
  return %1 : !torch.vtensor<[?,4],f32>
}
"""


def test_rebuild_expands_silu_and_mul():
    gm = rebuild_fx(_parse(SILU_AND_MUL))

    x, rows = gm.graph.find_nodes(op="placeholder")
    buffer, silu = _call_nodes(gm)
    assert (buffer.target, buffer.args, buffer.kwargs) == (
        torch.ops.aten.new_empty.default,
        (x, [rows, 4]),
        {},
    )
    assert (silu.target, silu.args, silu.kwargs) == (
        torch.ops._C.silu_and_mul.default,
        (buffer, x),
        {},
    )
    (output,) = gm.graph.find_nodes(op="output")
    assert output.args[0] is buffer


def test_rebuild_silu_and_mul_requires_one_result():
    src = """
func.func @main(%arg0: !torch.vtensor<[3,8],f32>) -> !torch.vtensor<[3,8],f32> {
  %int4 = torch.constant.int 4
  %0 = torch.prim.ListConstruct %int4 : (!torch.int) -> !torch.list<int>
  torch.operator "torch.kashi.silu_and_mul"(%arg0, %0) : (!torch.vtensor<[3,8],f32>, !torch.list<int>) -> ()
  return %arg0 : !torch.vtensor<[3,8],f32>
}
"""
    with pytest.raises(NotImplementedError, match="expected 1 result .*found 0"):
        rebuild_fx(_parse(src))


# --- kashi.mrope is restored as vLLM's in-place op. -------------------------

Q, K = "!torch.vtensor<[3,16],f32>", "!torch.vtensor<[3,8],f32>"
FLAT = "!torch.vtensor<[48],f32>"
MROPE = torch.ops.vllm.mrope.default
MROPE_CONFIG = (8, 8, 2, 1, 1, True, True)


def _mrope_call(result="%r", query="%query", key="%key", key_type=K):
    return (
        f'{result}:2 = torch.operator "torch.kashi.mrope"(%pos, {query}, {key}, '
        "%cache, %int8, %int8, %int2, %int1, %int1, %true, %true) : "
        f"(!torch.vtensor<[3,3],si64>, {Q}, {key_type}, !torch.vtensor<[32,8],f32>, "
        "!torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.bool, "
        f"!torch.bool) -> ({Q}, {key_type})"
    )


def _add_one(result, source, type_):
    return (
        f"{result} = torch.aten.add.Scalar {source}, %int1, %int1 : "
        f"{type_}, !torch.int, !torch.int -> {type_}"
    )


def _mrope_module(*body, returns=(("%r#0", Q), ("%r#1", K))):
    """``body`` follows ``%query = %q * 2`` and ``%key = %k * 2``."""
    values, types = (", ".join(column) for column in zip(*returns, strict=True))
    lines = "\n  ".join(body)
    return _parse(f"""
func.func @main(%pos: !torch.vtensor<[3,3],si64>, %q: {Q}, %k: {K}, %cache: !torch.vtensor<[32,8],f32>) -> ({types}) {{
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %int3 = torch.constant.int 3
  %int8 = torch.constant.int 8
  %int16 = torch.constant.int 16
  %int48 = torch.constant.int 48
  %true = torch.constant.bool true
  %flat = torch.prim.ListConstruct %int48 : (!torch.int) -> !torch.list<int>
  %shape = torch.prim.ListConstruct %int3, %int16 : (!torch.int, !torch.int) -> !torch.list<int>
  %query = torch.aten.mul.Scalar %q, %int2 : {Q}, !torch.int -> {Q}
  %key = torch.aten.mul.Scalar %k, %int2 : {K}, !torch.int -> {K}
  {lines}
  return {values} : {types}
}}
""")


def _output_args(gm):
    (output,) = gm.graph.find_nodes(op="output")
    return output.args[0]


def test_rebuild_restores_mrope_in_place():
    gm = rebuild_fx(_mrope_module(_mrope_call()))

    positions, _, _, cache = gm.graph.find_nodes(op="placeholder")
    # No copies, and no functional op or getitem is left.
    query, key, mrope = _call_nodes(gm)
    assert query.target is key.target is torch.ops.aten.mul.Scalar
    assert (mrope.target, mrope.args, mrope.kwargs) == (
        MROPE,
        (positions, query, key, cache, *MROPE_CONFIG),
        {},
    )
    assert _output_args(gm) == (query, key)


def test_rebuild_restores_mrope_with_unused_result():
    gm = rebuild_fx(_mrope_module(_mrope_call(), returns=[("%r#1", K)]))

    _, key, mrope = _call_nodes(gm)
    assert mrope.target is MROPE
    assert _output_args(gm) is key


def test_rebuild_restores_chained_mrope():
    second = _mrope_call("%s", "%r#0", "%r#1")
    gm = rebuild_fx(
        _mrope_module(_mrope_call(), second, returns=[("%s#0", Q), ("%s#1", K)])
    )

    query, key, *calls = _call_nodes(gm)
    assert [call.target for call in calls] == [MROPE, MROPE]
    assert all(call.args[1:3] == (query, key) for call in calls)
    assert _output_args(gm) == (query, key)


def test_rebuild_allows_mrope_operand_read_before_call():
    gm = rebuild_fx(
        _mrope_module(
            _add_one("%before", "%query", Q),
            _mrope_call(),
            returns=[("%before", Q), ("%r#0", Q)],
        )
    )

    query, _, before, mrope = _call_nodes(gm)
    assert before.target is torch.ops.aten.add.Scalar
    assert mrope.target is MROPE
    assert _output_args(gm) == (before, query)


# --- kashi.triton_launch_functional is restored as the in-place launch. -----

_TENSORS = "!torch.list<vtensor>"
TRITON = torch.ops.kashi.triton_launch.default


def _triton_call(
    result="%t", tensors="%query, %key", written="%int1", sizes="", allocations="[]"
):
    """Launch on ``tensors`` and new ``allocations`` of ``sizes``, writing the
    tensors at the indices ``written``."""
    count = len(written.split(","))
    size_types = ", ".join(["!torch.int"] * len(sizes.split(",")) if sizes else [])
    allocations = allocations.replace('"', "\\22")
    return f"""%tensors = torch.prim.ListConstruct {tensors} : ({Q}, {K}) -> {_TENSORS}
  %integers = torch.prim.ListConstruct %int3 : (!torch.int) -> !torch.list<int>
  %sizes = torch.prim.ListConstruct {sizes} : ({size_types}) -> !torch.list<int>
  %template = torch.constant.str "unused"
  %allocations = torch.constant.str "{allocations}"
  %written = torch.prim.ListConstruct {written} : ({", ".join(["!torch.int"] * count)}) -> !torch.list<int>
  {result}_list = torch.operator "torch.kashi.triton_launch_functional"(%tensors, %integers, %sizes, %template, %allocations, %written) : ({_TENSORS}, !torch.list<int>, !torch.list<int>, !torch.str, !torch.str, !torch.list<int>) -> {_TENSORS}"""


def test_rebuild_restores_triton_launch_in_place():
    gm = rebuild_fx(
        _mrope_module(
            _triton_call(),
            f"%t = torch.prim.ListUnpack %t_list : {_TENSORS} -> {K}",
            returns=[("%t", K)],
        )
    )

    query, key, launch = _call_nodes(gm)
    # No copies, and no functional op or getitem is left.
    assert (launch.target, launch.args) == (TRITON, ([query, key], [3], "unused"))
    assert _output_args(gm) is key


def test_rebuild_restores_triton_launch_with_unused_result():
    gm = rebuild_fx(
        _mrope_module(
            "%int0 = torch.constant.int 0",
            _triton_call(written="%int0, %int1"),
            f"%t:2 = torch.prim.ListUnpack %t_list : {_TENSORS} -> {Q}, {K}",
            returns=[("%t#1", K)],
        )
    )

    _, key, launch = _call_nodes(gm)
    assert launch.target is TRITON
    assert _output_args(gm) is key


def test_rebuild_allocates_triton_launch_buffers():
    """Buffers the functional op allocates are allocated before the launch,
    at their positions among its tensors, and are its results."""
    allocations = '[[0,2,"float32","cpu",false],[3,1,"bfloat16","cpu",true]]'
    gm = rebuild_fx(
        _mrope_module(
            _triton_call(
                written="%int1, %int3",
                sizes="%int3, %int16, %int8",
                allocations=allocations,
            ),
            f"%t:2 = torch.prim.ListUnpack %t_list : {_TENSORS} -> {K}, {K}",
            returns=[("%t#0", K), ("%t#1", K)],
        )
    )

    query, key, empty, zeros, launch = _call_nodes(gm)
    assert (empty.target, empty.args, empty.kwargs) == (
        torch.ops.aten.empty.memory_format,
        ([3, 16],),
        {"dtype": torch.float32, "device": torch.device("cpu")},
    )
    assert (zeros.target, zeros.args, zeros.kwargs) == (
        torch.ops.aten.zeros.default,
        ([8],),
        {"dtype": torch.bfloat16, "device": torch.device("cpu")},
    )
    assert launch.args == ([empty, query, key, zeros], [3], "unused")
    assert _output_args(gm) == (query, zeros)


@pytest.mark.parametrize(
    "body, returns, match",
    [
        # The old value of the written operand is read after the launch.
        (
            [
                _triton_call(),
                f"%t = torch.prim.ListUnpack %t_list : {_TENSORS} -> {K}",
            ],
            [("%t", K), ("%key", K)],
            "alias",
        ),
        # The list of results is used whole, not unpacked.
        (
            [
                _triton_call(),
                "%int0 = torch.constant.int 0",
                f"%t = torch.aten.cat %t_list, %int0 : {_TENSORS}, !torch.int -> {K}",
            ],
            [("%t", K)],
            "used whole",
        ),
    ],
)
def test_rebuild_rejects_unsafe_triton_launch(body, returns, match):
    module = _mrope_module(*body, returns=returns)
    with pytest.raises(NotImplementedError, match=rf"Triton launch.*{match}"):
        rebuild_fx(module)


_FLATTEN = f"%v = torch.aten.view %query, %flat : {Q}, !torch.list<int> -> {FLAT}"


@pytest.mark.parametrize(
    "body, returns, match",
    [
        (
            [_mrope_call(), _add_one("%x", "%query", Q)],
            [("%r#0", Q), ("%x", Q)],
            "alias",
        ),
        ([_mrope_call()], [("%r#0", Q), ("%key", K)], "alias"),
        (
            [_FLATTEN, _mrope_call(), _add_one("%x", "%v", FLAT)],
            [("%r#0", Q), ("%x", FLAT)],
            "alias",
        ),
        (
            [_mrope_call(), _FLATTEN, _add_one("%x", "%v", FLAT)],
            [("%r#0", Q), ("%x", FLAT)],
            "alias",
        ),
        (
            [
                f"%v = torch.aten.view %query, %shape : {Q}, !torch.list<int> -> {Q}",
                _mrope_call(query="%v"),
                _add_one("%x", "%query", Q),
            ],
            [("%r#0", Q), ("%x", Q)],
            "alias",
        ),
        ([_mrope_call(query="%q")], [("%r#0", Q)], "graph input"),
        (
            [
                f"%v = torch.aten.reshape %q, %shape : {Q}, !torch.list<int> -> {Q}",
                _mrope_call(query="%v"),
            ],
            [("%r#0", Q)],
            "graph input",
        ),
        (
            [_mrope_call(key="%query", key_type=Q)],
            [("%r#0", Q), ("%r#1", Q)],
            "shares storage",
        ),
        (
            [_mrope_call(), _mrope_call("%s", "%r#0", "%r#1")],
            [("%r#0", Q), ("%s#0", Q)],
            "alias",
        ),
    ],
    ids=[
        "query-read",
        "key-returned",
        "view-before",
        "view-after",
        "base-read",
        "block-argument",
        "block-argument-view",
        "same-value",
        "chained",
    ],
)
def test_rebuild_rejects_unsafe_mrope(body, returns, match):
    module = _mrope_module(*body, returns=returns)
    with pytest.raises(NotImplementedError, match=rf"vllm\.mrope.*{match}"):
        rebuild_fx(module)


_LIST = "!torch.list<vtensor<[3,16],f32>>"

# Ops that can return their input's storage as ``%v``, though their schemas do
# not declare a view. ``{x}`` is the input.
_HIDDEN_ALIASES = {
    "type_as": f"%v = torch.aten.type_as {{x}}, {{x}} : {Q}, {Q} -> {Q}",
    "dropout": f"""%false = torch.constant.bool false
  %p = torch.constant.float 0.0
  %v = torch.aten.dropout {{x}}, %p, %false : {Q}, !torch.float, !torch.bool -> {Q}""",
    "unsafe_split": f"""%int0 = torch.constant.int 0
  %l = torch.operator "torch.aten.unsafe_split.Tensor"({{x}}, %int3, %int0) : ({Q}, !torch.int, !torch.int) -> {_LIST}
  %v = torch.prim.ListUnpack %l : {_LIST} -> {Q}""",
    "broadcast_tensors": f"""%i = torch.prim.ListConstruct {{x}} : ({Q}) -> {_LIST}
  %l = torch.aten.broadcast_tensors %i : {_LIST} -> {_LIST}
  %v = torch.prim.ListUnpack %l : {_LIST} -> {Q}""",
    "mul_": f'%v = torch.operator "torch.aten.mul_.Scalar"({{x}}, %int2) : ({Q}, !torch.int) -> {Q}',
}


@pytest.mark.parametrize("alias", _HIDDEN_ALIASES.values(), ids=_HIDDEN_ALIASES)
@pytest.mark.parametrize(
    "source, returns, match",
    [
        ("%query", [("%r#0", Q), ("%query", Q)], "alias"),
        ("%q", [("%r#0", Q)], "graph input"),
    ],
    ids=["old-read", "graph-input"],
)
def test_rebuild_rejects_mrope_of_hidden_alias(alias, source, returns, match):
    module = _mrope_module(
        alias.format(x=source), _mrope_call(query="%v"), returns=returns
    )
    with pytest.raises(NotImplementedError, match=rf"vllm\.mrope.*{match}"):
        rebuild_fx(module)


def test_rebuild_rejects_read_of_hidden_alias_after_mrope():
    """The alias is made from the operand, not the other way around."""
    module = _mrope_module(
        _HIDDEN_ALIASES["type_as"].format(x="%query"),
        _mrope_call(),
        returns=[("%r#0", Q), ("%v", Q)],
    )
    with pytest.raises(NotImplementedError, match=r"vllm\.mrope.*alias"):
        rebuild_fx(module)


def test_rebuild_rejects_in_place_write_to_old_value_after_mrope():
    """The write is not read, but it would change the restored result."""
    module = _mrope_module(
        _mrope_call(),
        _HIDDEN_ALIASES["mul_"].format(x="%query"),
        returns=[("%r#0", Q), ("%r#1", K)],
    )
    with pytest.raises(NotImplementedError, match=r"vllm\.mrope.*alias"):
        rebuild_fx(module)


def test_rebuild_restores_mrope_of_linear_output():
    """``linear`` is composite like ``type_as``, but its result is always new."""
    weight = "!torch.vtensor<[16,16],f32>"
    gm = rebuild_fx(
        _mrope_module(
            "%none = torch.constant.none",
            f"%sizes = torch.prim.ListConstruct %int16, %int16 : (!torch.int, !torch.int) -> !torch.list<int>\n"
            f"  %w = torch.aten.new_zeros %q, %sizes, %none, %none, %none, %none : {Q}, !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> {weight}\n"
            f"  %v = torch.aten.linear %q, %w, %none : {Q}, {weight}, !torch.none -> {Q}",
            _mrope_call(query="%v"),
        )
    )

    (linear,) = gm.graph.find_nodes(
        op="call_function", target=torch.ops.aten.linear.default
    )
    (mrope,) = gm.graph.find_nodes(op="call_function", target=MROPE)
    assert mrope.args[1] is linear


def test_rebuild_mrope_requires_two_results():
    call = _mrope_call().replace("%r:2 =", "%r =").replace(f"-> ({Q}, {K})", f"-> {Q}")
    with pytest.raises(NotImplementedError, match="expected 2 results .*found 1"):
        rebuild_fx(_mrope_module(call, returns=[("%r", Q)]))
