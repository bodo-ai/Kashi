"""FX to MLIR importer built on IREE's packaged Torch FX importer."""

import operator
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from functools import partial

import torch
from iree.compiler import ir
from iree.compiler.extras.fx_importer import (
    ContextCache,
    FxImporter,
    GraphNodeImporter,
    IrType,
    node_canonicalize,
)
from torch._library.fake_class_registry import FakeScriptObject
from torch._library.opaque_object import get_opaque_type_name, register_opaque_type
from torch._opaque_base import OpaqueBase
from torch.utils import _pytree as pytree

from kashi import decompose
from kashi.aliasing import check_in_place, shares_graph_input, view_sources

# vLLM's attention writes its result into ``output`` and returns nothing, which
# value-semantic MLIR cannot express. ``import_fx`` replaces it with the
# functional ``kashi::unified_attention``, which returns the result, and
# ``rebuild_fx`` expands that back into the vLLM op writing a fresh buffer.
# vLLM's GDN attention ops, which write ``core_attn_out``, are handled the same
# way through ``kashi`` ops of the same name. Their result shape cannot be
# derived from their other operands, so the functional ops take it as ``size``,
# and ``zeroed`` records whether the buffer was zeros or uninitialized.
# vLLM's ``silu_and_mul``, which writes its first argument, is handled like them.
# vLLM's ``mrope`` rotates its inputs ``query`` and ``key`` in place. The
# functional ``kashi::mrope`` returns them, and ``rebuild_fx`` restores the
# in-place call, without copies, after checking that nothing reads the old ones.
# Triton launches are handled like ``mrope`` (see ``kashi.triton``).
_VLLM_ATTENTION = "vllm::unified_attention_with_output"
_GDN_OPS = frozenset({"vllm::cpu_gdn_attention_core", "vllm::qwen_gdn_attention_core"})
_VLLM_SILU_AND_MUL = "_C::silu_and_mul"
_VLLM_MROPE = "vllm::mrope"
_LIB = torch.library.Library("kashi", "FRAGMENT")


class _LayerName(OpaqueBase):
    """Names vLLM's opaque ``layer_name`` type in the schema below. Schemas
    report every opaque type as ``PyObject``, which cannot be parsed back."""


register_opaque_type(_LayerName, typ="reference")
_LIB.define(
    "unified_attention(Tensor query, Tensor key, Tensor value, "
    f"{get_opaque_type_name(_LayerName)} layer_name, "
    "Tensor? kv_cache_dummy_dep=None) -> Tensor"
)


@torch.library.register_fake("kashi::unified_attention", lib=_LIB)
def _(query, key, value, layer_name, kv_cache_dummy_dep=None):
    return torch.empty_like(query, memory_format=torch.contiguous_format)


def _fake_gdn(mixed_qkv, b, a, size, zeroed, layer_name):
    return mixed_qkv.new_zeros(size) if zeroed else mixed_qkv.new_empty(size)


for _name in sorted(_GDN_OPS):
    _name = _name.removeprefix("vllm::")
    _LIB.define(
        f"{_name}(Tensor mixed_qkv, Tensor b, Tensor a, SymInt[] size, "
        f"bool zeroed, {get_opaque_type_name(_LayerName)} layer_name) -> Tensor"
    )
    torch.library.register_fake(f"kashi::{_name}", _fake_gdn, lib=_LIB)


_LIB.define("silu_and_mul(Tensor input, SymInt[] size) -> Tensor")


@torch.library.register_fake("kashi::silu_and_mul", lib=_LIB)
def _(input, size):
    return input.new_empty(size)


_LIB.define(
    "mrope(Tensor positions, Tensor query, Tensor key, Tensor cos_sin_cache, "
    "SymInt head_size, SymInt rotary_dim, SymInt mrope_section_t, "
    "SymInt mrope_section_h, SymInt mrope_section_w, bool mrope_interleaved, "
    "bool is_neox_style) -> (Tensor, Tensor)"
)


@torch.library.register_fake("kashi::mrope", lib=_LIB)
def _(positions, query, key, *args):
    return torch.empty_like(query), torch.empty_like(key)


@dataclass(frozen=True)
class ImportedModule:
    """Imported Torch MLIR plus the information needed to restore Python results.

    ``module`` contains the normalized graph with flattened function results.
    ``out_spec`` records the original nested tuple/list/dict structure, including
    the distinction between returning one tensor and a one-element container.
    """

    module: ir.Module
    out_spec: pytree.TreeSpec


def import_fx(
    gm: torch.fx.GraphModule, *, decompose_custom_ops: bool = False
) -> ImportedModule:
    """Import ``gm`` as a Torch-dialect MLIR module.

    ``gm`` is an FX graph module with tensor example metadata, normally captured
    by Dynamo. The input graph is not modified; normalization runs on a
    structural copy. With ``decompose_custom_ops``, supported vLLM custom ops
    become ATen ops whose MLIR locations name their originating call (see
    :mod:`kashi.decompose`). Observable writes/aliases and unsupported variants
    that cannot safely be decomposed raise ``NotImplementedError``.

    Return an ``ImportedModule`` containing the MLIR module and the output-tree
    specification needed to reconstruct the graph's original Python results.
    """
    return _import_fx(gm, decompose_custom_ops=decompose_custom_ops)


def _import_fx(
    gm: torch.fx.GraphModule,
    *,
    decompose_custom_ops: bool = False,
    promote_iree_sigmoid: bool = False,
) -> ImportedModule:
    """Import a graph, optionally correcting IREE's low-precision sigmoid lowering."""
    normalized = _normalize(
        gm,
        decompose_custom_ops=decompose_custom_ops,
        promote_iree_sigmoid=promote_iree_sigmoid,
    )
    (output,) = normalized.graph.find_nodes(op="output")
    # FxImporter represents FX graph outputs as a sequence of MLIR function results.
    # For example: x, (x,), and [x] all lower to the same `return %x` in MLIR.
    # We preserve the original output structure as a TreeSpec so it can be
    # restored during FX graph reconstruction.
    leaves, out_spec = pytree.tree_flatten(output.args[0])
    # IREE's graph importer flattens only the outermost container. Flatten all
    # output pytrees here so reconstruction can restore nested structures.
    output.args = (tuple(leaves),)
    residual_fp8 = decompose_custom_ops and bool(torch.version.hip)
    importer = FxImporter(
        graph_node_importer_cls=partial(_LayoutNodeImporter, residual_fp8=residual_fp8)
    )
    _use_opaque_types(importer)
    importer.import_graph_module(normalized)
    if residual_fp8:
        importer.module.operation.attributes["kashi.enable_residual_fp8_quant"] = (
            ir.UnitAttr.get(context=importer.module.context)
        )
    return ImportedModule(importer.module, out_spec)


class _LayoutNodeImporter(GraphNodeImporter):
    """Preserve storage layout and opaque-operator contracts in Torch MLIR.

    Torch tensor types retain shapes and element types but not strides.
    The tensor interface between driver and partitioned segments is dense
    so needs an explicit layout marker so it can prove compliance.
    See [partitioning](../../../docs/partitioning.md), sections "Tensor layout
    and storage semantics" and "Internal dense views".
    Mark supported shape views with dense input and output, and slices with
    dense input even when the sliced result is strided.
    """

    _VIEWS = frozenset(
        {
            torch.ops.aten.view.default,
            torch.ops.aten.reshape.default,
            torch.ops.aten.select.int,
            torch.ops.aten.unsqueeze.default,
        }
    )

    def __init__(self, *args, residual_fp8=False, **kwargs):
        super().__init__(*args, **kwargs)
        self._residual_fp8 = residual_fp8
        self._row_ids = {} if residual_fp8 else None

    def _mark_dense_widening(self, node, value):
        """Keep BF16 source layout and symbolic row identity for residual FP8 fusion.

        The fused kernel bypasses these casts and reads the original buffers
        directly, so they must be contiguous and on the same GPU. See the
        [layout contract](../../../docs/partitioning.md#dense-bf16-cast-sources).
        """
        source = node.args[0] if node.args else node.kwargs["self"]
        tensor = source.meta.get("val")
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device.type != "cuda"
            or tensor.layout != torch.strided
            or tensor.dtype != torch.bfloat16
            or tensor.ndim not in (1, 2)
            or not tensor.is_contiguous()
        ):
            return
        context = value.type.context
        value.owner.attributes["kashi.dense_cast_source_device"] = ir.StringAttr.get(
            str(tensor.device), context=context
        )
        if tensor.ndim == 2 and isinstance(rows := tensor.shape[0], torch.SymInt):
            # Equal expressions in the same ShapeEnv prove equal runtime rows.
            key = (rows.node.shape_env, rows.node.expr)
            row_id = self._row_ids.setdefault(key, len(self._row_ids))
            value.owner.attributes["kashi.source_row_id"] = ir.IntegerAttr.get(
                ir.IntegerType.get_signless(64, context=context), row_id
            )

    def _import_torch_op_overload(self, loc, node, concrete_target=None):
        """Import a call and preserve schema-proven writes and fresh results.

        Operand indices follow the schema, including keyword/default arguments.
        Alias-returning calls remain conservative. This hook also sees kernels
        with no results, for which ``bind_node_value`` is never called.
        """
        # Canonicalization can drop a call or change its target; annotate only
        # the operation actually emitted, using that target's schema.
        if concrete_target is None:
            node = node_canonicalize(node)
            if node is None:
                return
            concrete_target = node.target
        super()._import_torch_op_overload(loc, node, concrete_target)
        schema = concrete_target._schema
        if any(result.alias_info is not None for result in schema.returns):
            return
        operation = self._b.operations[-1].operation
        if operation.name != "torch.operator":
            return
        # Generic Torch operators lack effect interfaces; keep the real schema
        # so a read-only weight cannot poison every model parameter as mutable.
        operation.attributes["kashi.schema_mutable_operands"] = (
            ir.DenseI64ArrayAttr.get(
                [
                    index
                    for index, argument in enumerate(schema.arguments)
                    if argument.alias_info is not None and argument.alias_info.is_write
                ],
                context=self._c,
            )
        )
        operation.attributes["kashi.schema_fresh_results"] = ir.UnitAttr.get(
            context=self._c
        )

    def bind_node_value(self, node, value, result_index=0):
        """Bind FX ``node`` to MLIR ``value``, then attach any view layout proof.

        ``node`` supplies the input/result tensor metadata, while ``value`` is
        its already-imported MLIR result. ``result_index`` is forwarded to the
        base importer's result binding. Return None. Missing tensor metadata is
        not evidence of contiguity, so such nodes remain unmarked and retain
        the conservative partitioning behavior.
        """
        super().bind_node_value(node, value, result_index)
        if node.op != "call_function":
            return
        if self._residual_fp8 and node.target == torch.ops.aten.to.dtype:
            self._mark_dense_widening(node, value)
        is_slice = node.target == torch.ops.aten.slice.Tensor
        if not is_slice and node.target not in self._VIEWS:
            return
        source = node.args[0] if node.args else node.kwargs["self"]
        tensors = (source.meta.get("val"),)
        if not is_slice:
            tensors += (node.meta.get("val"),)
        if all(
            isinstance(tensor, torch.Tensor)
            and tensor.layout == torch.strided
            and tensor.is_contiguous()
            for tensor in tensors
        ):
            # A local slice can index dense storage without exporting a dense result.
            attribute = "kashi.dense_slice_input" if is_slice else "kashi.dense_view"
            value.owner.attributes[attribute] = ir.UnitAttr.get(
                context=value.type.context
            )


class _OpaqueContextCache(ContextCache):
    """Type opaque objects and the shape/tensor sequences used by Dynamo."""

    def value_info_to_type(self, val, *, tensor_meta=None, mutable=False):
        if isinstance(val, FakeScriptObject):
            return IrType.parse("!torch.any", self._c)
        # torch.Size is a tuple subclass, including for a rank-zero tensor.
        if isinstance(val, torch.Size):
            return IrType.parse("!torch.list<int>", self._c)
        if isinstance(val, (tuple, list)):
            if all(isinstance(v, torch._subclasses.FakeTensor) for v in val):
                return IrType.parse("!torch.list<vtensor>", self._c)
            if val and all(isinstance(v, (int, torch.SymInt)) for v in val):
                return IrType.parse("!torch.list<int>", self._c)
        return super().value_info_to_type(val, tensor_meta=tensor_meta, mutable=mutable)

    def get_node_location(self, node):
        """Wrap a decomposed op's location in a NameLoc naming its origin call."""
        location = super().get_node_location(node)
        tag = node.meta.get(decompose.DECOMPOSED_FROM_KEY)
        if tag is None:
            return location
        return ir.Location.name(
            f"kashi.decomposed:{tag}",
            childLoc=location or ir.Location.unknown(self._c),
            context=self._c,
        )


def _use_opaque_types(importer: FxImporter) -> None:
    """Adapter: install the opaque-aware cache on this importer only. Uses
    IREE's private ``_cc``/``_c``/``_py_attr_tracker`` fields."""
    importer._cc = _OpaqueContextCache(
        importer._c, py_attr_tracker=importer._py_attr_tracker
    )


def _normalize(
    gm: torch.fx.GraphModule,
    *,
    decompose_custom_ops: bool = False,
    promote_iree_sigmoid: bool = False,
) -> torch.fx.GraphModule:
    """Normalize a raw Dynamo FX graph into a form supported by FxImporter.

    FxImporter expects a functionalized graph consisting of ATen operators. Such graphs
    are typically obtained through AOTAutograd, which may also apply unwanted
    decompositions of higher-level operators such as linear.

    This function makes the minimal changes required for compatibility with FxImporter,
    including rewriting operators to their ATen equivalents and normalizing node
    metadata. Of the operators that write to their arguments, it functionalizes only
    specific vLLM ones, before any decomposition.
    """
    graph = torch.fx.Graph()
    output = graph.graph_copy(gm.graph, {})
    graph.output(output)
    _expand_split_outputs(graph)

    for node in list(graph.nodes):
        _normalize_meta(node)
        if node.op in ("call_function", "call_method"):
            _rewrite(graph, node)
    if decompose_custom_ops:
        decompose.decompose_custom_ops(graph)
    if promote_iree_sigmoid:
        _promote_iree_op(graph)
    # Decomposition and precision promotion can introduce new dtype conversions.
    # Check them before MLIR import discards the input strides needed below.
    _keep_strided_dtype_changes_in_driver(graph)

    graph.eliminate_dead_code(is_impure_node=_is_impure)
    graph.lint()
    return torch.fx.GraphModule(gm, graph)


def _keep_strided_dtype_changes_in_driver(graph: torch.fx.Graph) -> None:
    """Keep conversions of noncontiguous inputs in the PyTorch driver.

    A real dtype change needs new storage, so
    the C++ partitioner can normally keep it with neighboring arithmetic
    instead of partitioning the graph because ``to.dtype`` might return an alias.

    That storage-independence proof says nothing about the INPUT layout.
    A transpose or a slice can leave noncontiguous data.
    Passing noncontiguous storage as ordinary dense storage would
    give a kernel the wrong element addresses unless it were explicitly repacked.
    See [partitioning](../../../docs/partitioning.md), sections "Tensor layout
    and storage semantics" and "Noncontiguous dtype changes".

    Rewrite the conversion itself as ``_to_copy``, an operation the partitioner
    keeps in the Python driver. PyTorch then performs the existing conversion
    with the original layout semantics. This is not a second conversion copy:
    changing element representation already requires materializing a new tensor.
    Memory-format and non-blocking options are preserved. A later segment import
    may still need to pack that result into contiguous storage; keeping the
    conversion here also preserves observable layout before that boundary.

    Example (abridged FX; a transposed [2,3] tensor is [3,2] with strides [1,3],
    rather than the dense row-major strides [2,1]):

        Before: wide = aten.to.dtype(transposed_bf16, torch.float32)
        After:  wide = aten._to_copy(transposed_bf16, dtype=torch.float32)

    Mutate ``graph`` in place and return None. Contiguous inputs, same-dtype
    calls, and calls without enough tensor/dtype metadata are left unchanged;
    this function does not infer a layout proof from missing information.
    """
    for node in graph.find_nodes(op="call_function", target=torch.ops.aten.to.dtype):
        source, dtype, non_blocking, _, memory_format = decompose.bind_arguments(node)
        value = source.meta.get("val")
        if (
            not isinstance(value, torch.Tensor)
            or not isinstance(dtype, torch.dtype)
            or value.dtype == dtype
            or value.is_contiguous()
        ):
            continue
        # Replace the existing allocation/conversion; do not insert an extra
        # contiguous() call, which would add another full tensor copy.
        _replace(
            graph,
            node,
            torch.ops.aten._to_copy.default,
            (source,),
            {
                "dtype": dtype,
                "non_blocking": non_blocking,
                "memory_format": memory_format,
            },
        )


def _promote_iree_op(
    graph: torch.fx.Graph,
    operations: AbstractSet[torch._ops.OpOverload] = frozenset(
        {torch.ops.aten.sigmoid.default}
    ),
) -> None:
    """Compute selected low-precision tensor operations in FP32, then cast back.

    Tensor operands with FP16 or BF16 metadata are promoted; other operands and
    keyword arguments are preserved. Selected operations must support FP32
    tensor inputs and produce a single floating-point tensor.
    """
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target not in operations:
            continue
        example = node.meta.get("val")
        if not isinstance(example, torch.Tensor) or example.dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            continue

        # Reuse a cast when the same tensor occurs more than once in an op.
        promoted_inputs = {}

        def promote_input(source, promoted_inputs=promoted_inputs):
            value = source.meta.get("val")
            if not isinstance(value, torch.Tensor) or value.dtype not in (
                torch.float16,
                torch.bfloat16,
            ):
                return source
            if source not in promoted_inputs:
                promoted = graph.call_function(
                    torch.ops.aten.to.dtype, (source, torch.float32)
                )
                promoted.meta = dict(source.meta)
                promoted.meta["val"] = value.to(torch.float32)
                promoted_inputs[source] = promoted
            return promoted_inputs[source]

        # IREE may round intermediate arithmetic in the input dtype, whereas
        # PyTorch calculates some operations in FP32. Keep the cast back before
        # consumers so subsequent fusion preserves the original rounding point.
        with graph.inserting_before(node):
            args = torch.fx.node.map_arg(node.args, promote_input)
            kwargs = torch.fx.node.map_arg(node.kwargs, promote_input)
            operation = graph.call_function(node.target, args, kwargs)
            result = graph.call_function(
                torch.ops.aten.to.dtype, (operation, example.dtype)
            )
        operation.meta = dict(node.meta)
        operation.meta["val"] = example.to(torch.float32)
        result.meta = dict(node.meta)
        node.replace_all_uses_with(result)
        graph.erase_node(node)


def _is_impure(node: torch.fx.Node) -> bool:
    """Keep every non-ATen operator during dead-code elimination: custom ops can
    have side effects their schemas do not declare, e.g. vLLM's KV-cache update
    and the attention that consumes its dependency."""
    target = node.target
    if isinstance(target, torch._ops.OpOverload) and target.namespace != "aten":
        return True
    return node.is_impure()


def _expand_split_outputs(graph: torch.fx.Graph) -> None:
    """Preserve statically sized Tensor.split tuples before the ATen rewrite.

    An FX node alone cannot distinguish the method's tuple from a native ATen
    split's list. Only literal sections guarantee a fixed output arity; scalar
    split sizes can yield a different number of pieces at runtime.
    """
    (output,) = graph.find_nodes(op="output")

    def expand(value):
        """Expand an output split node into individually indexed tuple elements."""
        if not isinstance(value, torch.fx.Node):
            return value
        if value.op != "call_method" or value.target != "split":
            return value
        sections = (
            value.args[1] if len(value.args) >= 2 else value.kwargs.get("split_size")
        )
        if not isinstance(sections, (list, tuple)):
            raise NotImplementedError(
                f"Tensor.split output requires statically sized sections: {value.format_node()}"
            )
        example = value.meta.get("val", value.meta.get("example_value"))
        if not isinstance(example, (tuple, list)) or len(example) != len(sections):
            raise NotImplementedError(
                f"Tensor.split output requires matching example metadata: {value.format_node()}"
            )
        items = []
        with graph.inserting_before(output):
            for index, item in enumerate(example):
                element = graph.call_function(operator.getitem, (value, index))
                element.meta["val"] = item
                items.append(element)
        return tuple(items)

    output.args = (pytree.tree_map(expand, output.args[0]),)


def _normalize_meta(node: torch.fx.Node) -> None:
    """Populate the metadata fields expected by FxImporter."""
    if "val" not in node.meta:
        if "example_value" not in node.meta:
            return
        node.meta["val"] = node.meta["example_value"]

    val = node.meta["val"]
    # An empty plain list is ambiguous with an empty list of tensors. Size's
    # operator schema identifies it as a shape even for rank-zero tensors.
    if (
        node.op == "call_function"
        and node.target is torch.ops.aten.size.default
        and isinstance(val, (list, tuple))
        and all(isinstance(dim, (int, torch.SymInt)) for dim in val)
    ):
        val = node.meta["val"] = torch.Size(val)
    if isinstance(val, torch.Size):
        return

    # FxImporter expects lists rather than tuples for tensor sequences.
    if isinstance(val, tuple):
        node.meta["val"] = list(val)


def _rewrite(graph: torch.fx.Graph, node: torch.fx.Node) -> None:
    """Rewrite a Dynamo FX node into a form supported by FxImporter.

    Dynamo graphs may contain Python functions, tensor method calls, and operator
    overload packets rather than concrete ATen operators.
    """
    target = node.target
    if node.op == "call_function":
        if (
            isinstance(target, torch._ops.HigherOrderOperator)
            and target.name() == "triton_kernel_wrapper_mutation"
        ):
            _functionalize_triton(graph, node)
            return
        if isinstance(target, torch._ops.OpOverloadPacket):
            _resolve_packet(node)
            target = node.target
        if isinstance(target, torch._ops.OpOverload):
            if target._schema.name == _VLLM_ATTENTION:
                _functionalize_attention(graph, node)
            elif target._schema.name in _GDN_OPS:
                _functionalize_gdn(graph, node)
            elif target._schema.name == _VLLM_SILU_AND_MUL:
                _functionalize_silu_and_mul(graph, node)
            elif target._schema.name == _VLLM_MROPE:
                _functionalize_mrope(graph, node)
            return
        if target is operator.getitem:
            source, index = node.args
            if isinstance(source, torch.fx.Node) and isinstance(
                source.meta.get("val"), torch.Tensor
            ):
                _rewrite_tensor_index(graph, node, source, index)
            return
        if target in (
            operator.add,
            operator.sub,
            operator.mul,
            operator.mod,
            operator.eq,
            operator.lt,
            operator.and_,
        ):
            _rewrite_tensor_binary(graph, node)
            return
        if target in (torch.rsqrt, torch.sigmoid):
            op = (
                torch.ops.aten.rsqrt.default
                if target is torch.rsqrt
                else torch.ops.aten.sigmoid.default
            )
            _replace(graph, node, op, node.args, node.kwargs)
            return
        if target is torch.nn.functional.silu:
            if len(node.args) != 1 or node.kwargs not in ({}, {"inplace": False}):
                raise NotImplementedError(f"Unsupported SiLU: {node.format_node()}")
            _replace(graph, node, torch.ops.aten.silu.default, node.args, {})
            return
        if target is torch._C._nn.linear:
            _replace(graph, node, torch.ops.aten.linear.default, node.args, node.kwargs)
            return
        if target is torch._C._autograd._get_data_attr:
            _replace(graph, node, torch.ops.aten.detach.default, node.args, node.kwargs)
            return
        if target is torch.nn.functional.embedding:
            _rewrite_embedding(graph, node)
            return
        if target is torch.chunk:
            _rewrite_chunk(graph, node)
            return
        if target is torch.arange:
            if not 1 <= len(node.args) <= 3 or "out" in node.kwargs:
                raise NotImplementedError(f"Unsupported arange: {node.format_node()}")
            kwargs = dict(node.kwargs)
            if kwargs.pop("requires_grad", False) not in (False, None):
                raise NotImplementedError(f"Unsupported arange: {node.format_node()}")
            op = (
                torch.ops.aten.arange.default,
                torch.ops.aten.arange.start,
                torch.ops.aten.arange.start_step,
            )[len(node.args) - 1]
            _replace(graph, node, op, node.args, kwargs)
            return
        if target is torch.where and len(node.args) == 3 and not node.kwargs:
            _replace(graph, node, torch.ops.aten.where.self, node.args, {})
            return
        if (
            target is torch.cat
            and node.args
            and isinstance(node.args[0], (list, tuple))
        ):
            _replace(
                graph,
                node,
                torch.ops.aten.cat.default,
                (list(node.args[0]), *node.args[1:]),
                node.kwargs,
            )
            return
        if target is torch.empty_like:
            kwargs = dict(node.kwargs)
            # ATen's factory has no requires_grad argument; accepting True
            # would silently lose the autograd semantics of the FX graph.
            requires_grad = kwargs.pop("requires_grad", None)
            if requires_grad is not None and requires_grad is not False:
                raise NotImplementedError(
                    f"Unsupported allocation requires_grad: {node.format_node()}"
                )
            _replace(graph, node, torch.ops.aten.empty_like.default, node.args, kwargs)
            return
        if target in (torch.empty, torch.zeros):
            op = (
                torch.ops.aten.empty.memory_format
                if target is torch.empty
                else torch.ops.aten.zeros.default
            )
            _rewrite_factory(graph, node, op, ())
            return
        if target is torch.Size:
            _fold_size(node)
            return
    elif node.op == "call_method":
        if target == "new_empty":
            _rewrite_factory(
                graph, node, torch.ops.aten.new_empty.default, node.args[:1]
            )
            return
        if target == "to":
            dtype = node.args[1] if len(node.args) > 1 else node.kwargs.get("dtype")
            # Tensor.to has device and tensor overloads too; only a dtype
            # selects aten.to.dtype without changing the original semantics.
            if isinstance(dtype, torch.dtype):
                _replace(graph, node, torch.ops.aten.to.dtype, node.args, node.kwargs)
                return
        if target in ("long", "float"):
            if len(node.args) != 1 or node.kwargs:
                raise NotImplementedError(
                    f"Unsupported Tensor.{target}: {node.format_node()}"
                )
            dtype = torch.int64 if target == "long" else torch.float32
            _replace(graph, node, torch.ops.aten.to.dtype, (node.args[0], dtype), {})
            return
        if (
            target == "pow"
            and len(node.args) == 2
            and isinstance(node.args[1], (int, float))
        ):
            _replace(
                graph, node, torch.ops.aten.pow.Tensor_Scalar, node.args, node.kwargs
            )
            return
        if target == "unsqueeze":
            _replace(
                graph, node, torch.ops.aten.unsqueeze.default, node.args, node.kwargs
            )
            return
        if target == "mean":
            _rewrite_mean(graph, node)
            return
        if target == "size":
            _rewrite_size(graph, node)
            return
        if target == "split":
            _rewrite_split(graph, node)
            return
        if target == "permute":
            if not node.args or node.kwargs:
                raise NotImplementedError(
                    f"Unsupported Tensor.permute: {node.format_node()}"
                )
            source, *dims = node.args
            # Tensor.permute accepts either positional dimensions or one tuple.
            if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
                dims = list(dims[0])
            _replace(graph, node, torch.ops.aten.permute.default, (source, dims), {})
            return
        if target == "t":
            if len(node.args) != 1 or node.kwargs:
                raise NotImplementedError(f"Unsupported Tensor.t: {node.format_node()}")
            _replace(graph, node, torch.ops.aten.t.default, node.args, {})
            return
        if target == "contiguous":
            if (
                len(node.args) != 1
                or set(node.kwargs) - {"memory_format"}
                or (
                    "memory_format" in node.kwargs
                    and not isinstance(
                        node.kwargs["memory_format"], torch.memory_format
                    )
                )
            ):
                raise NotImplementedError(
                    f"Unsupported Tensor.contiguous: {node.format_node()}"
                )
            _replace(
                graph, node, torch.ops.aten.contiguous.default, node.args, node.kwargs
            )
            return
        if target == "flatten":
            if (
                not node.args
                or len(node.args) > 3
                or set(node.kwargs) - {"start_dim", "end_dim"}
                or (len(node.args) > 1 and "start_dim" in node.kwargs)
                or (len(node.args) > 2 and "end_dim" in node.kwargs)
            ):
                raise NotImplementedError(
                    f"Unsupported Tensor.flatten: {node.format_node()}"
                )
            _replace(
                graph, node, torch.ops.aten.flatten.using_ints, node.args, node.kwargs
            )
            return
        if target in ("view", "reshape"):
            if not node.args or node.kwargs:
                raise NotImplementedError(
                    f"Unsupported Tensor.{target}: {node.format_node()}"
                )
            x, *shape = node.args
            if len(shape) == 1 and _is_shape_list_node(shape[0]):
                # A runtime shape list is already the complete shape operand.
                shape = shape[0]
            elif len(shape) == 1 and isinstance(shape[0], (list, tuple)):
                shape = list(shape[0])
            op = (
                torch.ops.aten.view.default
                if target == "view"
                else torch.ops.aten.reshape.default
            )
            _replace(graph, node, op, (x, shape), {})
            return
        if target == "chunk":
            _rewrite_chunk(graph, node)
            return

    raise NotImplementedError(
        f"Unsupported FX node {node.format_node()} ({node.op} {target!r})"
    )


def _rewrite_factory(graph, node, op, receiver):
    kwargs = dict(node.kwargs)
    if "out" in kwargs:
        # The functional ATen allocation cannot represent an out= write.
        raise NotImplementedError(f"Unsupported allocation out=: {node.format_node()}")
    # ATen's functional factory has no requires_grad argument.
    requires_grad = kwargs.pop("requires_grad", None)
    if requires_grad is not None and requires_grad is not False:
        raise NotImplementedError(
            f"Unsupported allocation requires_grad: {node.format_node()}"
        )
    args = node.args[len(receiver) :]
    if "size" in kwargs:
        if args:
            raise NotImplementedError(
                f"Duplicate allocation size: {node.format_node()}"
            )
        size = kwargs.pop("size")
    elif args:
        size = args[0] if len(args) == 1 else args
    else:
        raise NotImplementedError(f"Missing allocation size: {node.format_node()}")
    # A size() result is already a runtime list; a single dimension is not.
    if not _is_shape_list_node(size):
        size = list(size) if isinstance(size, (list, tuple)) else [size]
    _replace(graph, node, op, (*receiver, size), kwargs)


def _rewrite_tensor_binary(graph: torch.fx.Graph, node: torch.fx.Node) -> None:
    """Select the ATen tensor or scalar overload for tensor-first arithmetic."""
    left, right = node.args
    if not isinstance(left, torch.fx.Node) or not isinstance(
        left.meta.get("val"), torch.Tensor
    ):
        raise NotImplementedError(
            f"Unsupported tensor arithmetic: {node.format_node()}"
        )
    packet = {
        operator.add: torch.ops.aten.add,
        operator.sub: torch.ops.aten.sub,
        operator.mul: torch.ops.aten.mul,
        operator.mod: torch.ops.aten.remainder,
        operator.eq: torch.ops.aten.eq,
        operator.lt: torch.ops.aten.lt,
        operator.and_: torch.ops.aten.bitwise_and,
    }[node.target]
    if isinstance(right, torch.fx.Node) and isinstance(
        right.meta.get("val"), torch.Tensor
    ):
        target = packet.Tensor
    elif isinstance(right, (int, float, complex)):
        target = packet.Scalar
    else:
        raise NotImplementedError(
            f"Unsupported tensor arithmetic: {node.format_node()}"
        )
    _replace(graph, node, target, node.args, node.kwargs)


def _rewrite_tensor_index(
    graph: torch.fx.Graph, node: torch.fx.Node, source, index
) -> None:
    """Lower supported tensor indexing forms to equivalent ATen operations."""
    if (
        isinstance(index, torch.fx.Node)
        and isinstance(value := index.meta.get("val"), torch.Tensor)
        and value.dtype in (torch.int32, torch.int64)
        and value.ndim > 0
    ):
        # Non-scalar tensor indexing copies and preserves the index shape and
        # negative-index semantics. A scalar tensor index instead produces a
        # view, so it must not be rewritten to this copying ATen operation.
        _replace(graph, node, torch.ops.aten.index.Tensor, (source, [index]), {})
        return
    if type(index) is int or _is_symint(index):
        _replace(graph, node, torch.ops.aten.select.int, (source, 0, index), {})
        return
    if isinstance(index, slice):
        dim = 0
    elif (
        isinstance(index, tuple)
        and len(index) == 2
        and index[0] is Ellipsis
        and isinstance(index[1], slice)
    ):
        dim, index = -1, index[1]
    else:
        raise NotImplementedError(f"Unsupported tensor indexing: {node.format_node()}")
    step = 1 if index.step is None else index.step
    _replace(
        graph,
        node,
        torch.ops.aten.slice.Tensor,
        (source, dim, index.start, index.stop, step),
        {},
    )


def _rewrite_mean(graph: torch.fx.Graph, node: torch.fx.Node) -> None:
    """Normalize Tensor.mean's scalar dimension to the ATen dimension-list form."""
    if len(node.args) > 1 and "dim" in node.kwargs:
        raise NotImplementedError(f"Unsupported Tensor.mean: {node.format_node()}")
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    if dim is None:
        raise NotImplementedError(f"Unsupported Tensor.mean: {node.format_node()}")
    dims = list(dim) if isinstance(dim, (list, tuple)) else [dim]
    kwargs = {key: value for key, value in node.kwargs.items() if key != "dim"}
    _replace(
        graph,
        node,
        torch.ops.aten.mean.dim,
        (node.args[0], dims, *node.args[2:]),
        kwargs,
    )


def _resolve_packet(node: torch.fx.Node) -> None:
    """Resolve an operator overload packet to a concrete operator overload.

    FxImporter expects an OpOverload with a specific operator schema rather than an
    OpOverloadPacket. Dynamo may emit overload packets, particularly for custom
    operators such as vllm.unified_kv_cache_update.
    """
    packet = node.target
    # numpy_T's default and `a` overloads have identical view signatures.
    if packet is torch.ops.aten.numpy_T:
        node.target = packet.default
        return
    overloads = packet.overloads()
    if len(overloads) != 1:
        raise NotImplementedError(
            f"Ambiguous overload packet {packet} (overloads {overloads}): "
            f"{node.format_node()}"
        )
    node.target = getattr(packet, overloads[0])


def _functionalize_attention(graph: torch.fx.Graph, node: torch.fx.Node) -> None:
    """Replace vLLM's ``unified_attention_with_output`` call with equivalent
    functional version ``kashi.unified_attention`` (a dummy without implementation).

    Only safe when nothing else can observe the write: ``output`` must be a
    contiguous, query-shaped view of a fresh ``empty`` that nothing reads
    after the call through another alias.
    """

    def reject(reason):
        raise NotImplementedError(
            f"Cannot functionalize attention, {reason}: {node.format_node()}"
        )

    # Check output shape and other properties to match pattern
    bound = torch.fx.operator_schemas.normalize_function(
        node.target, node.args, node.kwargs, normalize_to_only_use_kwargs=True
    ).kwargs
    output, query = bound["output"], bound["query"]
    if bound["output_scale"] is not None or bound["output_block_scale"] is not None:
        reject("output_scale and output_block_scale are unsupported")
    out, q = output.meta["val"], query.meta["val"]
    if not out.is_contiguous():
        reject("output is not contiguous")
    if (out.shape, out.dtype) != (q.shape, q.dtype):
        reject("output and query differ in shape or dtype")
    base = output
    while base.target is torch.ops.aten.view.default:
        base = base.args[0]
    if base.target is not torch.ops.aten.empty.memory_format:
        reject(f"output is not a fresh buffer (it comes from {base.name})")

    node_order = {n: i for i, n in enumerate(graph.nodes)}
    for alias in _derived_before(base, node, node_order) - {output}:
        if any(node_order[user] > node_order[node] for user in alias.users):
            reject(f"{alias.name} aliases output and is used after the call")

    output_users = [
        user for user in output.users if node_order[user] > node_order[node]
    ]
    with graph.inserting_before(node):
        result = graph.call_function(
            torch.ops.kashi.unified_attention.default,
            (query, bound["key"], bound["value"], bound["layer_name"]),
            {"kv_cache_dummy_dep": bound["kv_cache_dummy_dep"]},
        )
    result.meta = dict(output.meta)
    for user in output_users:
        user.replace_input_with(output, result)
    graph.erase_node(node)


def _derived_before(base: torch.fx.Node, call: torch.fx.Node, node_order) -> set:
    """``base`` and every node computed from it before ``call``."""
    found, stack = {base}, [base]
    while stack:
        for user in stack.pop().users:
            if (
                user is not call
                and node_order[user] < node_order[call]
                and user not in found
            ):
                found.add(user)
                stack.append(user)
    return found


def _fresh_buffer_size(graph, node, output, source, factories, reject):
    """Return the size of ``output``, a buffer ``node`` writes, after checking
    that a new buffer with ``source``'s dtype and device can replace it.

    ``output`` must come directly from one of ``factories``, which maps each
    accepted allocation to the index of its size argument, and have no earlier
    use, which could write to it or create another alias.
    """
    if output.target not in factories:
        names = " or ".join(
            target._schema.name.removeprefix("aten::") for target in factories
        )
        reject(f"the output is not a fresh {names} buffer (it is {output.name})")
    out, src = output.meta["val"], source.meta["val"]
    if (out.dtype, out.device) != (src.dtype, src.device):
        reject(f"the output and {source.name} differ in dtype or device")
    node_order = {n: i for i, n in enumerate(graph.nodes)}
    if any(node_order[user] < node_order[node] for user in output.users):
        reject("the output is used before the call")
    return output.args[factories[output.target]]


def _functionalize_gdn(graph: torch.fx.Graph, node: torch.fx.Node) -> None:
    """Replace a vLLM GDN attention call (see ``_GDN_OPS``) with the functional
    version of the same name in ``kashi`` (a dummy without implementation).

    The kernel can leave all or part of its output buffer unwritten (e.g. it
    returns early during profiling), so the buffer's initial contents are
    observable. Only safe for a fresh zeros or uninitialized (vLLM's CUDA
    path) buffer, which ``rebuild_fx`` recreates as recorded in ``zeroed``.

    Calls with ``use_aiter``, which write a second buffer, are left unchanged:
    the MLIR does not model their writes.
    """

    def reject(reason):
        raise NotImplementedError(
            f"Cannot functionalize GDN attention, {reason}: {node.format_node()}"
        )

    # The ops name their arguments differently. Only the Qwen op has use_aiter;
    # without it, vLLM's schema still marks ``a`` as written, but it is not.
    qkv, b, a, output, layer_name, *use_aiter = decompose.bind_arguments(node)
    if any(use_aiter):
        return
    factories = {
        torch.ops.aten.zeros.default: 0,
        torch.ops.aten.empty.memory_format: 0,
    }
    size = _fresh_buffer_size(graph, node, output, qkv, factories, reject)
    zeroed = output.target is torch.ops.aten.zeros.default
    name = node.target._schema.name.removeprefix("vllm::")
    with graph.inserting_before(node):
        result = graph.call_function(
            getattr(torch.ops.kashi, name).default,
            (qkv, b, a, size, zeroed, layer_name),
        )
    result.meta = dict(output.meta)
    graph.erase_node(node)
    output.replace_all_uses_with(result)


def _functionalize_silu_and_mul(graph: torch.fx.Graph, node: torch.fx.Node) -> None:
    """Replace vLLM's ``silu_and_mul`` call with equivalent functional version
    ``kashi.silu_and_mul`` (a dummy without implementation).

    The kernel writes its whole output buffer, so the buffer's initial contents
    do not matter.
    """

    def reject(reason):
        raise NotImplementedError(
            f"Cannot functionalize silu_and_mul, {reason}: {node.format_node()}"
        )

    # The output buffer's name differs between vLLM builds.
    output, source = decompose.bind_arguments(node)
    factories = {
        torch.ops.aten.empty.memory_format: 0,
        torch.ops.aten.new_empty.default: 1,
    }
    size = _fresh_buffer_size(graph, node, output, source, factories, reject)
    with graph.inserting_before(node):
        result = graph.call_function(
            torch.ops.kashi.silu_and_mul.default, (source, size)
        )
    result.meta = dict(output.meta)
    graph.erase_node(node)
    output.replace_all_uses_with(result)


def _split_piece(node: torch.fx.Node) -> tuple[torch.fx.Node, int] | None:
    """The split (or chunk) and the index of its piece that ``node`` is, or is
    a view of, if any."""
    while sources := view_sources(node):
        if node.target is operator.getitem:
            split, index = node.args
            return (split, index) if type(index) is int and index >= 0 else None
        (node,) = sources
    return None


def _functionalize_mrope(graph: torch.fx.Graph, node: torch.fx.Node) -> None:
    """Replace vLLM's ``mrope`` call, which rotates ``query`` and ``key`` in
    place, with equivalent functional version ``kashi.mrope`` (a dummy without
    implementation), which returns them.

    Only safe when nothing else can observe the writes (see ``check_in_place``).

    Calls whose ``query`` and ``key`` are different pieces of one split (attention
    without query/key norms) are left unchanged: the MLIR does not model their
    writes. The checks cannot tell that the pieces do not overlap.
    """
    args = decompose.bind_arguments(node)
    mutated = args[1:3]
    query_piece, key_piece = (_split_piece(operand) for operand in mutated)
    if query_piece and key_piece:
        (query_split, query_index), (key_split, key_index) = query_piece, key_piece
        if query_split is key_split and query_index != key_index:
            return
    node_order = {n: i for i, n in enumerate(graph.nodes)}
    with graph.inserting_before(node):
        result = graph.call_function(torch.ops.kashi.mrope.default, tuple(args))
        rotated = [
            graph.call_function(operator.getitem, (result, i))
            for i in range(len(mutated))
        ]
    result.meta = {**node.meta, "val": [old.meta["val"] for old in mutated]}
    for old, new in zip(mutated, rotated, strict=True):
        new.meta = dict(old.meta)
        for user in list(old.users):
            # The new nodes have no position; they read the old values.
            if node_order.get(user, -1) > node_order[node]:
                user.replace_input_with(old, new)
    # Later nodes are not normalized yet, so a view made by one of them counts
    # as a read. That can only reject more graphs.
    check_in_place(graph, node, mutated, "vllm.mrope")
    graph.erase_node(node)


def _functionalize_triton(graph: torch.fx.Graph, node: torch.fx.Node) -> None:
    """Replace a Triton launch, which writes some of its tensor operands in
    place, with ``kashi.triton_launch_functional``, which returns them.

    Written buffers that exist only for the launch (see ``_launch_buffers``)
    are not operands: the functional op allocates them. The other written
    operands are only safe when nothing else can observe the writes (see
    ``check_in_place``).

    Launches that write a graph input, or may share storage with one, are kept
    as ``kashi.triton_launch``: the MLIR does not model their writes. So are
    launches that write nothing.
    """
    from kashi.triton import _encode_launch, _written_tensors, encode_allocations

    tensors, integers, template = _encode_launch(node)
    written = _written_tensors(node, tensors)
    mutated = [tensors[index] for index in written]
    if not mutated or any(shares_graph_input(tensor) for tensor in mutated):
        _replace(
            graph,
            node,
            torch.ops.kashi.triton_launch.default,
            (tensors, integers, template),
            {},
        )
        return
    node_order = {n: i for i, n in enumerate(graph.nodes)}
    buffers = _launch_buffers(graph, node, mutated, node_order)
    sizes, allocations = encode_allocations(
        {tensors.index(buffer): spec for buffer, spec in buffers.items()}
    )
    operands = [tensor for tensor in tensors if tensor not in buffers]
    with graph.inserting_before(node):
        result = graph.call_function(
            torch.ops.kashi.triton_launch_functional.default,
            (operands, integers, sizes, template, allocations, written),
        )
        new_values = [
            graph.call_function(operator.getitem, (result, i))
            for i in range(len(mutated))
        ]
    result.meta = {**node.meta, "val": [old.meta["val"] for old in mutated]}
    for old, new in zip(mutated, new_values, strict=True):
        new.meta = dict(old.meta)
        for user in list(old.users):
            # The new nodes have no position; they read the old values.
            if node_order.get(user, -1) > node_order[node]:
                user.replace_input_with(old, new)
    graph.erase_node(node)
    # The buffers, and allocations made from them, are now unused; dead-code
    # elimination removes them. Check the new call, whose operands name each
    # tensor once.
    written_operands = [tensor for tensor in mutated if tensor not in buffers]
    check_in_place(graph, result, written_operands, "Triton launch")


# Allocations whose result can be recreated from its size, dtype and device:
# the index of the size argument and whether the buffer starts as zeros.
_FACTORIES = {
    torch.ops.aten.empty.memory_format: (0, False),
    torch.ops.aten.zeros.default: (0, True),
    torch.ops.aten.new_empty.default: (1, False),
    torch.ops.aten.new_zeros.default: (1, True),
}
# Allocations shaped like their first argument, and whether they are zeros.
_LIKE_FACTORIES = {
    torch.ops.aten.empty_like.default: False,
    torch.ops.aten.zeros_like.default: True,
}


def _allocation_size(node: torch.fx.Node) -> list | None:
    """The size ``node`` allocates, if it is an allocation whose size is a
    list of ints and ``SymInt`` nodes. A dimension of a tensor that is not
    such an allocation is ``(tensor, dim)``, for ``_materialize_size``."""
    if node.op != "call_function":
        return None
    if node.target in _FACTORIES:
        size = node.args[_FACTORIES[node.target][0]]
        return list(size) if isinstance(size, (list, tuple)) else None
    source = node.args[0] if node.target in _LIKE_FACTORIES else None
    if not isinstance(source, torch.fx.Node):
        return None
    size = _allocation_size(source)
    if size is not None:
        return size
    return [(source, dim) for dim in range(source.meta["val"].dim())]


def _materialize_size(graph: torch.fx.Graph, size: list) -> list:
    """Turn each ``(tensor, dim)`` placeholder in ``size`` into a
    ``sym_size(tensor, dim)`` node, so the size is read from ``tensor`` at run
    time, as the ``*_like`` allocation it replaces did. This holds even for
    dimensions that are static in the traced example: they are never folded
    to constants."""
    materialized = []
    for item in size:
        if isinstance(item, tuple):
            source, dim = item
            node = graph.call_function(torch.ops.aten.sym_size.int, (source, dim))
            node.meta["val"] = source.meta["val"].shape[dim]
            item = node
        materialized.append(item)
    return materialized


def _launch_buffers(
    graph: torch.fx.Graph,
    launch: torch.fx.Node,
    written: list[torch.fx.Node],
    node_order,
) -> dict[torch.fx.Node, tuple]:
    """The written tensors that exist only for ``launch``, each with its size,
    dtype, device and whether it starts as zeros.

    Such a buffer is a new contiguous allocation (see ``_FACTORIES``) that
    nothing uses before the launch, except other such buffers allocated like
    it (e.g. ``gate_out = empty_like(q_out)``). Its later uses read the
    launch's result, so the functional op can allocate it instead. Sizes
    taken from other tensors are computed before ``launch``.
    """
    buffers = {}
    for tensor in written:
        size = _allocation_size(tensor)
        value = tensor.meta.get("val")
        if (
            size is not None
            and isinstance(value, torch.Tensor)
            and value.layout == torch.strided
            and value.dim() == len(size)
            and value.is_contiguous()
        ):
            buffers[tensor] = size
    changed = True
    while changed:
        changed = False
        for buffer in list(buffers):
            if any(
                user is not launch
                and node_order[user] < node_order[launch]
                and user not in buffers
                for user in buffer.users
            ):
                del buffers[buffer]
                changed = True
    specs = {}
    for buffer, size in buffers.items():
        value = buffer.meta["val"]
        zero = _FACTORIES.get(buffer.target, (None, None))[1]
        if zero is None:
            zero = _LIKE_FACTORIES[buffer.target]
        with graph.inserting_before(launch):
            size = _materialize_size(graph, size)
        specs[buffer] = (size, value.dtype, value.device, zero)
    return specs


def _is_shape_list_node(value) -> bool:
    """Return whether an FX node's example metadata describes a shape list."""
    if not isinstance(value, torch.fx.Node):
        return False
    example = value.meta.get("val", value.meta.get("example_value"))
    return isinstance(example, (torch.Size, list, tuple)) and all(
        isinstance(dim, (int, torch.SymInt)) for dim in example
    )


def _rewrite_size(graph: torch.fx.Graph, node: torch.fx.Node) -> None:
    """Replace a Tensor.size call with its matching ATen overload in graph."""
    if (
        not 1 <= len(node.args) <= 2
        or set(node.kwargs) - {"dim"}
        or len(node.args) == 2
        and "dim" in node.kwargs
    ):
        raise NotImplementedError(f"Unsupported Tensor.size: {node.format_node()}")
    x = node.args[0]
    if len(node.args) == 1 and "dim" not in node.kwargs:
        _replace(graph, node, torch.ops.aten.size.default, (x,), {})
    else:
        dim = node.args[1] if len(node.args) == 2 else node.kwargs["dim"]
        if dim is None:
            raise NotImplementedError(f"Unsupported Tensor.size: {node.format_node()}")
        _replace(graph, node, torch.ops.aten.size.int, (x, dim), {})


def _rewrite_split(graph: torch.fx.Graph, node: torch.fx.Node) -> None:
    """Replace Tensor.split with the scalar-size or section-list ATen overload."""
    if (
        not 1 <= len(node.args) <= 3
        or set(node.kwargs) - {"split_size", "dim"}
        or len(node.args) >= 2
        and "split_size" in node.kwargs
        or len(node.args) == 3
        and "dim" in node.kwargs
        or len(node.args) == 1
        and "split_size" not in node.kwargs
    ):
        raise NotImplementedError(f"Unsupported Tensor.split: {node.format_node()}")
    x = node.args[0]
    sections = node.args[1] if len(node.args) >= 2 else node.kwargs["split_size"]
    dim = node.args[2] if len(node.args) == 3 else node.kwargs.get("dim", 0)
    target = (
        torch.ops.aten.split_with_sizes.default
        if isinstance(sections, (list, tuple)) or _is_shape_list_node(sections)
        else torch.ops.aten.split.Tensor
    )
    # IREE's importer expects list-valued schema operands as Python lists;
    # tuple sections are otherwise treated as multiple independent operands.
    if isinstance(sections, tuple):
        sections = list(sections)
    _replace(graph, node, target, (x, sections, dim), {})


def _rewrite_embedding(graph: torch.fx.Graph, node: torch.fx.Node) -> None:
    """Rewrite torch.nn.functional.embedding to its ATen equivalent.

    The functional and ATen operators have different argument orders and default values.
    Normalize the arguments to match the ATen schema.
    """
    bound = torch.fx.operator_schemas.normalize_function(
        torch.nn.functional.embedding,
        node.args,
        node.kwargs,
        normalize_to_only_use_kwargs=True,
    ).kwargs
    if bound.get("max_norm") is not None:
        raise NotImplementedError(
            f"embedding with max_norm mutates its weight: {node.format_node()}"
        )
    padding_idx = bound.get("padding_idx")
    _replace(
        graph,
        node,
        torch.ops.aten.embedding.default,
        (
            bound["weight"],
            bound["input"],
            -1 if padding_idx is None else padding_idx,
            bound.get("scale_grad_by_freq", False),
            bound.get("sparse", False),
        ),
        {},
    )


def _rewrite_chunk(graph: torch.fx.Graph, node: torch.fx.Node) -> None:
    """Rewrite torch.chunk and Tensor.chunk to their ATen equivalent.

    Normalize positional and keyword arguments to match the ATen schema.
    """
    x, chunks, *rest = node.args
    dim = rest[0] if rest else node.kwargs.get("dim", 0)
    _replace(graph, node, torch.ops.aten.chunk.default, (x, chunks, dim), {})


def _fold_size(node: torch.fx.Node) -> None:
    """Eliminate torch.Size constructors, which FxImporter does not support.

    Replace uses of the constructor with an equivalent list of dimensions, preserving
    both static and symbolic sizes.
    """
    (dims,) = node.args
    if not all(isinstance(d, int) or _is_symint(d) for d in dims):
        raise NotImplementedError(
            f"torch.Size with unsupported dimensions: {node.format_node()}"
        )
    for user in list(node.users):
        user.replace_input_with(node, list(dims))
    node.graph.erase_node(node)


def _is_symint(value) -> bool:
    return isinstance(value, torch.fx.Node) and isinstance(
        value.meta.get("val"), torch.SymInt
    )


def _replace(graph: torch.fx.Graph, node: torch.fx.Node, target, args, kwargs) -> None:
    """Replace an FX node with a call_function node targeting an ATen operator."""
    with graph.inserting_before(node):
        # FxImporter does not support call_method nodes.
        new = graph.call_function(target, tuple(args), dict(kwargs))
    new.meta = node.meta
    node.replace_all_uses_with(new)
    graph.erase_node(node)
