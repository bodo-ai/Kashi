"""MLIR to FX reconstruction for Torch-dialect modules produced by ``import_fx``."""

import operator
from collections.abc import Callable, Mapping

import torch
from iree.compiler import ir
from iree.compiler.extras.fx_importer import (
    TORCH_DTYPE_TO_INT,
    TORCH_MEMORY_FORMAT_TO_INT,
)
from torch.utils import _pytree as pytree

from kashi import importer, residual_fp8_quant, triton  # noqa: F401 (register torch.ops.kashi)
from kashi.aliasing import check_in_place

# --- Adapter: private PyTorch APIs used for schema-driven binding. ----------


def _resolve(op, name: str) -> torch._ops.OpOverload:
    """Resolve an MLIR operator name to a callable PyTorch OpOverload.

    For example:
        "torch.aten.linear" -> torch.ops.aten.linear.default
        "torch.aten.add.Tensor" -> torch.ops.aten.add.Tensor
        "torch.vllm.unified_kv_cache_update" ->
            torch.ops.vllm.unified_kv_cache_update.default

    If no overload is specified, assume "default".
    """
    if not name.startswith("torch."):
        raise _error(op, f"malformed operator name {name!r}")
    namespace, _, rest = name.removeprefix("torch.").partition(".")
    base, _, overload = rest.partition(".")
    overload = overload or "default"
    # torch.ops creates namespaces on demand, and a namespace object has its
    # own attributes (e.g. ``name``); only an OpOverloadPacket is an operator.
    packet = getattr(getattr(torch.ops, namespace), base, None)
    if (
        not isinstance(packet, torch._ops.OpOverloadPacket)
        or overload not in packet.overloads()
    ):
        raise _error(op, f"no torch.ops.{namespace}.{base}.{overload}")
    return getattr(packet, overload)


# The importer encodes dtypes with this table; decoding with its inverse keeps
# both directions in step.
_INT_TO_DTYPE = {v: k for k, v in TORCH_DTYPE_TO_INT.items()}
_INT_TO_MEMORY_FORMAT = {v: k for k, v in TORCH_MEMORY_FORMAT_TO_INT.items()}


def _decode(argument, value, op):
    """Decode literals representing PyTorch-specific argument types.

    For example (MLIR types omitted):
        %dtype = torch.constant.int 5
        %cpu = torch.constant.device "cpu"
        %y = torch.aten.empty.memory_format %size, %dtype, %none,
            %cpu, %none, %none

    The operator schema tells us to interpret 5 as torch.float16 and "cpu" as
    torch.device("cpu").
    """
    # Use real_type because type represents enums such as ScalarType as int.
    kind = str(argument.real_type)
    if kind.startswith("Optional[") and kind.endswith("]"):
        kind = kind[len("Optional[") : -1]
    if kind == "ScalarType" and isinstance(value, int):
        if value not in _INT_TO_DTYPE:
            raise _error(op, f"{argument.name}: unknown ScalarType {value}")
        return _INT_TO_DTYPE[value]
    if kind == "Device" and isinstance(value, str):
        return torch.device(value)
    if kind == "MemoryFormat" and value is not None:
        if value not in _INT_TO_MEMORY_FORMAT:
            raise _error(op, f"{argument.name}: unknown MemoryFormat {value}")
        return _INT_TO_MEMORY_FORMAT[value]
    if kind == "Layout" and value is not None:
        raise _error(op, f"{argument.name}: only None is supported for {kind}")
    return value


# --- Reconstruction. --------------------------------------------------------


def rebuild_fx(
    module: ir.Module,
    out_spec: pytree.TreeSpec | None = None,
    *,
    segment_handlers: Mapping[str, Callable] | None = None,
) -> torch.fx.GraphModule:
    """Reconstruct an executable FX graph from a Torch-dialect MLIR module.

    MLIR block arguments become FX placeholders. Operations are translated in program
    order, mapping SSA values to FX nodes, Python literals, or containers to preserve
    data dependencies.

    *out_spec* restores the original FX output structure (e.g. x vs. (x,)). Without it,
    results are returned as a tuple unless there is exactly one.
    *segment_handlers* maps private ``func.call`` targets to callables that
    splice a compiled segment into the graph and return its result values.
    Such a graph may contain opaque, non-executable kernel calls. ``module``
    is not modified.
    """
    block = _main_block(module, allow_declarations=segment_handlers is not None)
    graph = torch.fx.Graph()
    values = {}

    for i, arg in enumerate(block.arguments):
        if not _supported_argument_type(str(arg.type)):
            raise NotImplementedError(
                f"Unsupported block argument %arg{i} of type {arg.type}: "
                "only !torch.vtensor, !torch.int and !torch.any arguments "
                "are supported"
            )
        values[arg] = graph.placeholder(f"arg{i}")

    for op in block.operations:
        name = op.operation.name
        operands = [values[v] for v in op.operands]
        if name == "func.return":
            graph.output(_output(op, operands, out_spec))
            continue
        if name in _STRUCTURAL:
            results = _STRUCTURAL[name](graph, op, operands)
        elif name.startswith("torch.aten."):
            results = _call(graph, op, name, operands, max_results=1, min_results=1)
        elif name == "torch.operator":
            qualified = ir.StringAttr(op.attributes["name"]).value
            if qualified == "torch.kashi.unified_attention":
                results = _expand_attention(graph, op, operands)
            elif qualified in (
                "torch.kashi.cpu_gdn_attention_core",
                "torch.kashi.qwen_gdn_attention_core",
            ):
                original = qualified.replace("torch.kashi.", "torch.vllm.")
                results = _expand_gdn(graph, op, operands, original)
            elif qualified == "torch.kashi.silu_and_mul":
                results = _expand_silu_and_mul(graph, op, operands)
            elif qualified == "torch.kashi.mrope":
                results = _build_mrope(graph, op, operands)
            else:
                results = _call(graph, op, qualified, operands, max_results=None)
        elif name == "func.call" and segment_handlers is not None:
            callee = ir.FlatSymbolRefAttr(op.attributes["callee"]).value
            if callee not in segment_handlers:
                raise _error(op, f"no compiled segment handler for @{callee}")
            results = segment_handlers[callee](graph, operands)
            if len(results) != len(op.results):
                raise _error(
                    op,
                    f"@{callee} returned {len(results)} values for {len(op.results)} results",
                )
        else:
            raise _error(op, "unsupported operation")
        for result, value in zip(op.results, results, strict=True):
            values[result] = value

    _restore_in_place(graph)
    graph.lint()
    return torch.fx.GraphModule(torch.nn.Module(), graph)


def _main_block(module: ir.Module, *, allow_declarations: bool = False) -> ir.Block:
    """Find the entry block, allowing private segment declarations for drivers."""
    ops = list(module.body.operations)
    functions = [op for op in ops if op.operation.name == "func.func"]
    mains = [
        op
        for op in functions
        if ir.StringAttr(op.attributes["sym_name"]).value == "main"
    ]
    declarations = [op for op in functions if op not in mains]
    if (
        len(functions) != len(ops)
        or len(mains) != 1
        or (declarations and not allow_declarations)
        or any(
            "sym_visibility" not in op.attributes
            or ir.StringAttr(op.attributes["sym_visibility"]).value != "private"
            or len(op.regions[0].blocks) != 0
            for op in declarations
        )
    ):
        raise NotImplementedError(
            "Expected a module containing exactly one func.func @main"
        )
    (region,) = mains[0].regions
    blocks = list(region.blocks)
    if len(blocks) != 1:
        raise _error(mains[0], f"expected 1 block, found {len(blocks)}")
    return blocks[0]


def _supported_argument_type(type_str: str) -> bool:
    return type_str.startswith("!torch.vtensor") or type_str in (
        "!torch.int",
        "!torch.any",
    )


def _call(graph, op, name, operands, *, max_results, min_results=0):
    """Reconstruct an MLIR operator as an FX call_function node.

    Use the operator schema to decode literals and distinguish positional and
    keyword-only arguments, since MLIR represents all operands positionally.

    For example (MLIR types omitted):
        %z = torch.aten.add.Tensor %x, %y, %alpha

    Becomes:
        z = torch.ops.aten.add.Tensor(x, y, alpha=alpha)

    Opaque multi-result calls execute once and expose their tuple components:
        %values, %indices = torch.operator "torch.aten.topk"(...)
        -> pair = torch.ops.aten.topk.default(...)
           values, indices = operator.getitem(pair, 0), operator.getitem(pair, 1)
    """
    target = _resolve(op, name)
    if max_results is None:
        max_results = len(target._schema.returns)
    num_results = len(op.results)
    if not min_results <= num_results <= max_results:
        expected = (
            f"{max_results}" if min_results == max_results else f"at most {max_results}"
        )
        raise _error(op, f"expected {expected} result, found {num_results}")
    arguments = target._schema.arguments
    if len(operands) != len(arguments):
        raise _error(op, f"expected {len(arguments)} operands, found {len(operands)}")
    args, kwargs = [], {}
    for argument, value in zip(arguments, operands):
        value = _decode(argument, value, op)
        if argument.kwarg_only:
            kwargs[argument.name] = value
        else:
            args.append(value)
    node = graph.call_function(target, tuple(args), kwargs)
    if num_results > 1:
        return [
            graph.call_function(operator.getitem, (node, index))
            for index in range(num_results)
        ]
    return [node] if num_results else []


def _expand_attention(graph, op, operands):
    """Expand ``kashi.unified_attention`` (see ``import_fx``) back into vLLM's
    ``unified_attention_with_output`` writing a fresh buffer, the result."""
    target = _resolve(op, "torch.vllm.unified_attention_with_output")
    if len(op.results) != 1 or len(operands) != 5:
        raise _error(
            op,
            f"expected 1 result and 5 operands, found {len(op.results)} "
            f"and {len(operands)}",
        )
    query, key, value, layer_name, dep = operands
    output = graph.call_function(
        torch.ops.aten.empty_like.default,
        (query,),
        {"memory_format": torch.contiguous_format},
    )
    graph.call_function(
        target, (query, key, value, output, layer_name), {"kv_cache_dummy_dep": dep}
    )
    return [output]


def _expand_gdn(graph, op, operands, name):
    """Expand a functional GDN attention op (see ``import_fx``) back into the
    vLLM op ``name`` writing a fresh buffer, the result. The kernel can leave
    all or part of the buffer unwritten, so it is allocated as the input graph
    did: zeros or uninitialized, as ``zeroed`` records."""
    target = _resolve(op, name)
    if len(op.results) != 1 or len(operands) != 6:
        raise _error(
            op,
            f"expected 1 result and 6 operands, found {len(op.results)} "
            f"and {len(operands)}",
        )
    mixed_qkv, b, a, size, zeroed, layer_name = operands
    if type(zeroed) is not bool:
        raise _error(op, "zeroed must be a constant bool")
    factory = torch.ops.aten.new_zeros if zeroed else torch.ops.aten.new_empty
    output = graph.call_function(factory.default, (mixed_qkv, size))
    graph.call_function(target, (mixed_qkv, b, a, output, layer_name))
    return [output]


def _expand_silu_and_mul(graph, op, operands):
    """Expand ``kashi.silu_and_mul`` (see ``import_fx``) back into vLLM's op
    writing a fresh buffer, the result."""
    target = _resolve(op, "torch._C.silu_and_mul")
    if len(op.results) != 1 or len(operands) != 2:
        raise _error(
            op,
            f"expected 1 result and 2 operands, found {len(op.results)} "
            f"and {len(operands)}",
        )
    source, size = operands
    output = graph.call_function(torch.ops.aten.new_empty.default, (source, size))
    graph.call_function(target, (output, source))
    return [output]


def _build_mrope(graph, op, operands):
    """Build ``kashi.mrope`` (see ``import_fx``) and its two results, which
    ``_restore_in_place`` replaces once the graph is complete."""
    _resolve(op, "torch.vllm.mrope")
    if len(op.results) != 2 or len(operands) != 11:
        raise _error(
            op,
            f"expected 2 results and 11 operands, found {len(op.results)} "
            f"and {len(operands)}",
        )
    rotated = graph.call_function(torch.ops.kashi.mrope.default, tuple(operands))
    return [graph.call_function(operator.getitem, (rotated, i)) for i in range(2)]


def _mrope_writes(graph, node):
    """``vllm.mrope`` for ``kashi.mrope``: the in-place call, its arguments,
    the values of the results, and the operands it writes."""
    written = list(node.args[1:3])
    return torch.ops.vllm.mrope.default, node.args, written, written


def _triton_writes(graph, node):
    """``kashi.triton_launch`` for ``kashi.triton_launch_functional``. The
    buffers the functional op allocates are allocated before ``node``."""
    tensors, integers, sizes, template, allocations, written = node.args

    def allocate(size, dtype, device, zero):
        factory = (
            torch.ops.aten.zeros.default if zero else torch.ops.aten.empty.memory_format
        )
        return graph.call_function(factory, (size,), {"dtype": dtype, "device": device})

    with graph.inserting_before(node):
        launch_tensors = triton.insert_allocations(
            tensors, sizes, allocations, allocate
        )
    return (
        torch.ops.kashi.triton_launch.default,
        (launch_tensors, integers, template),
        [launch_tensors[index] for index in written],
        [
            launch_tensors[index]
            for index in written
            if launch_tensors[index] in tensors
        ],
    )


# Functional ops restored in place: name in errors, and the in-place call.
_IN_PLACE = {
    torch.ops.kashi.mrope.default: ("vllm.mrope", _mrope_writes),
    torch.ops.kashi.triton_launch_functional.default: (
        "Triton launch",
        _triton_writes,
    ),
}


def _restore_in_place(graph):
    """Replace each ``kashi.mrope`` and ``kashi.triton_launch_functional``
    with the original op, which writes operands in place.
    The outputs are replaced with those operands.

    Rejects cases where the operands are used after the call since writing them
    inplace would make the later read invalid. For example,

        r   = kashi.mrope(pos, q, k, ...)
        q_r = getitem(r, 0)
        k_r = getitem(r, 1)
        z   = add(q, 1)            # wants the UNROTATED q
        y   = attn(q_r, k_r)       # wants the ROTATED q

    cannot be replaced with:

        vllm.mrope(pos, q, k, ...)
        z = add(q, 1)              # now reads the rotated q: wrong result
        y = attn(q, k)

    """
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target not in _IN_PLACE:
            continue
        tag, writes = _IN_PLACE[node.target]
        target, args, results, written_operands = writes(graph, node)
        check_in_place(graph, node, written_operands, tag)
        with graph.inserting_before(node):
            graph.call_function(target, args)
        for result in list(node.users):
            if result.target is not operator.getitem:
                raise NotImplementedError(
                    f"{tag} result is used whole by {result.format_node()}"
                )
            result.replace_all_uses_with(results[result.args[1]])
            graph.erase_node(result)
        graph.erase_node(node)


def _output(op, operands, out_spec):
    """Restore the original FX output structure from MLIR return operands.

    For example:
        return %x

    May be reconstructed as x, (x,), or [x], depending on out_spec.
    """
    if out_spec is None:
        return operands[0] if len(operands) == 1 else tuple(operands)
    if out_spec.num_leaves != len(operands):
        raise _error(
            op,
            f"out_spec expects {out_spec.num_leaves} values, found {len(operands)}",
        )
    return pytree.tree_unflatten(operands, out_spec)


def _constant(attr_type):
    """Create a handler that converts MLIR constants to Python literals.

    Unlike MLIR, FX does not require separate nodes for literal arguments.

    For example (MLIR types omitted):
        %dim = torch.constant.int -1
        %n = torch.constant.int 3
        %y = torch.aten.chunk %x, %n, %dim

    Becomes:
        y = torch.ops.aten.chunk.default(x, 3, -1)
    """

    def convert(graph, op, operands):
        return [attr_type(op.attributes["value"]).value]

    return convert


def _list_unpack(graph, op, operands):
    """Rewrite MLIR ListUnpack operations as individual FX getitem calls.

    For example (MLIR types omitted):
        %chunks = torch.aten.chunk %x, %n, %dim
        %1:2 = torch.prim.ListUnpack %chunks

    Becomes:
        chunks = torch.ops.aten.chunk.default(x, n, dim)
        getitem = operator.getitem(chunks, 0)
        getitem_1 = operator.getitem(chunks, 1)
    """
    (src,) = operands
    if not isinstance(src, torch.fx.Node):
        raise _error(op, "only the result of an operation can be unpacked")
    # Import specializes ListUnpack to the example length. Do not index unused
    # elements: a later execution may produce a shorter dynamic split list.
    return [
        graph.call_function(operator.getitem, (src, i)) if any(result.uses) else None
        for i, result in enumerate(op.results)
    ]


# Structural operations have no corresponding PyTorch dispatcher operator
# and are instead reconstructed as Python literals, lists, or getitem calls.
_STRUCTURAL = {
    "torch.prim.ListUnpack": _list_unpack,
    "torch.constant.int": _constant(ir.IntegerAttr),
    "torch.constant.float": _constant(ir.FloatAttr),
    "torch.constant.bool": _constant(ir.BoolAttr),
    "torch.constant.device": _constant(ir.StringAttr),
    "torch.constant.str": _constant(ir.StringAttr),
    "torch.constant.none": lambda graph, op, operands: [None],
    # %size = torch.prim.ListConstruct %a, %b -> [a, b]
    "torch.prim.ListConstruct": lambda graph, op, operands: [list(operands)],
}


def _error(op, reason: str) -> NotImplementedError:
    return NotImplementedError(
        f"Unsupported MLIR op {op.operation.name} at {op.location}: {reason}"
    )
