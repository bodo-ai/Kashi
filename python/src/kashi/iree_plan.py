"""
Create and apply plans to FX Graphs based on compiled segments. Plans specify which nodes
get replaced, what their inputs/outputs are and which nodes are left as is.
"""

from copy import deepcopy

import torch
from iree.compiler import ir
from torch.utils import _pytree as pytree

from kashi import decompose
from kashi.importer import (
    _SOURCE_ID,
    _VLLM_MROPE,
    _VLLM_SILU_AND_MUL,
    _functionalize_mrope,
    _functionalize_silu_and_mul,
    _is_impure,
    _normalize_meta,
    _promote_iree_op,
    _resolve_packet,
    _rewrite,
)
from kashi.iree_reassembly import _segment_functions


def _prepare_source(gm, decompose_custom_ops):
    sigmoid = {torch.sigmoid, torch.ops.aten.sigmoid, torch.ops.aten.sigmoid.default}
    if not decompose_custom_ops and not any(
        node.op == "call_function" and node.target in sigmoid for node in gm.graph.nodes
    ):
        return gm
    graph = deepcopy(gm.graph)
    for node in graph.nodes:
        _normalize_meta(node)
    if decompose_custom_ops:
        functionalizers = {
            _VLLM_SILU_AND_MUL: _functionalize_silu_and_mul,
            _VLLM_MROPE: _functionalize_mrope,
        }
        for node in list(graph.nodes):
            if node.op != "call_function":
                continue
            target = node.target
            if isinstance(target, torch._ops.OpOverloadPacket) and (
                target._qualified_op_name in decompose._DECOMPOSITIONS
                or target._qualified_op_name in functionalizers
            ):
                _resolve_packet(node)
            if not isinstance(node.target, torch._ops.OpOverload):
                continue
            name = node.target.name()
            if name == _VLLM_SILU_AND_MUL:
                output, _ = decompose.bind_arguments(node)
                if output.target is torch.empty or output.target == "new_empty":
                    _rewrite(graph, output)
            if name in functionalizers:
                functionalizers[name](graph, node)
        decompose.decompose_custom_ops(graph)
        graph.eliminate_dead_code(is_impure_node=_is_impure)
    _promote_iree_op(graph, sigmoid)
    graph.lint()
    return torch.fx.GraphModule(gm, graph)


def _source_node(op, nodes, index):
    if not 0 <= index < len(nodes) or nodes[index].op in ("output", "placeholder"):
        raise RuntimeError(f"Invalid FX source ID {index} on {op.operation.name}")
    return nodes[index]


def _bindings(op, nodes):
    if _SOURCE_ID not in op.attributes:
        return {}
    indices = ir.DenseI64ArrayAttr(op.attributes[_SOURCE_ID])
    return {
        value: _source_node(op, nodes, index)
        for value, index in zip(op.results, indices, strict=True)
        if index != -1
    }


def _bind_region(plan, symbol, inputs, outputs, members):
    if not members or not members.isdisjoint(plan):
        raise RuntimeError(f"Missing or overlapping FX region for @{symbol}")
    first, last = min(members), max(members)
    anchor = first
    if inputs:
        latest = max(inputs)
        if latest >= last:
            raise RuntimeError(f"Unscheduled input for @{symbol} at {first.name}")
        anchor = min(node for node in members if node > latest)
    node = first
    while node < last:
        if node not in members and _is_impure(node):
            raise RuntimeError(f"@{symbol} crosses effect at {node.name}")
        node = node.next
    for node in members:
        external = node.users.keys() - members - plan.keys()
        if external and node not in outputs:
            raise RuntimeError(f"@{symbol} omits live FX result {node.name}")
        if any(user < anchor for user in external):
            raise RuntimeError(f"@{symbol} runs after a consumer of {node.name}")
    plan.update(dict.fromkeys(members))
    plan[anchor] = symbol, inputs, outputs


def plan(gm, driver, functions, handlers):
    """Construct a plan for rebuilding the FX graph. The plan is a mapping from FX nodes to either None (if the node is copied as-is) or a tuple of (symbol, inputs, outputs) if the node is replaced by a handler call."""
    main = _segment_functions(driver)["main"]
    block = main.regions[0].blocks[0]
    nodes = list(gm.graph.nodes)
    placeholders = gm.graph.find_nodes(op="placeholder")
    if len(block.arguments) != len(placeholders):
        raise RuntimeError("Driver argument count does not match source FX inputs")
    sources = dict(zip(block.arguments, placeholders, strict=True))
    regions = []
    for op in block.operations:
        if op.operation.name != "func.call":
            sources.update(_bindings(op, nodes))
            continue
        symbol = ir.FlatSymbolRefAttr(op.attributes["callee"]).value
        if symbol not in functions or symbol not in handlers:
            raise RuntimeError(f"Missing compiled segment or handler for @{symbol}")
        signature = ir.FunctionType(
            ir.TypeAttr(functions[symbol].attributes["function_type"]).value
        )
        for actual, formal in (
            (op.operands, signature.inputs),
            (op.results, signature.results),
        ):
            if [v.type for v in actual] != list(formal):
                raise RuntimeError(f"Segment ABI mismatch for @{symbol}")
        try:
            inputs = tuple(sources[v] for v in op.operands)
            bindings = _bindings(op, nodes)
            outputs = tuple(bindings[v] for v in op.results)
            indices = ir.DenseI64ArrayAttr(op.attributes["kashi.fx_members"])
        except KeyError as error:
            raise RuntimeError(
                f"Missing FX provenance for @{symbol}: {error}"
            ) from error
        members = frozenset(_source_node(op, nodes, index) for index in indices)
        if not members.issuperset(outputs):
            raise RuntimeError(f"Unowned FX result for @{symbol}")
        regions.append((symbol, inputs, outputs, members))
        sources.update(zip(op.results, outputs, strict=True))

    plan = {}
    elided = set()
    if "kashi.fx_elided" in main.attributes:
        elided = {
            _source_node(main, nodes, index)
            for index in ir.DenseI64ArrayAttr(main.attributes["kashi.fx_elided"])
        }
    all_members = {node for _, _, _, members in regions for node in members}
    required = all_members | {node for _, inputs, _, _ in regions for node in inputs}
    for node in reversed(nodes):
        if node in required:
            continue
        if node in elided:
            if all(user in plan or user in all_members for user in node.users):
                plan[node] = None
        elif all(user in plan for user in node.users) and not _is_impure(node):
            plan[node] = None
    for region in regions:
        _bind_region(plan, *region)

    (output,) = gm.graph.find_nodes(op="output")
    expected = [
        node
        for node in pytree.tree_leaves(output.args[0])
        if isinstance(node, torch.fx.Node) and node in plan
    ]
    actual = [
        sources[value]
        for value in block.operations[-1].operands
        if sources.get(value) in plan
    ]
    if actual != expected:
        raise RuntimeError(
            f"Driver result {actual} does not match FX output {expected}"
        )
    return plan


def apply_plan(gm, plan, handlers):
    """Rebuild the FX graph according to the given plan and handlers. If a node isn't in the plan, it is copied as-is. If a node is in the plan, it is replaced by the corresponding handler call."""
    graph = torch.fx.Graph()
    values = {}
    for node in gm.graph.nodes:
        if node not in plan:
            values[node] = graph.node_copy(node, values.__getitem__)
        elif plan[node] is not None:
            symbol, inputs, outputs = plan[node]
            results = handlers[symbol](graph, [values[source] for source in inputs])
            if len(results) != len(outputs):
                raise RuntimeError(
                    f"@{symbol} returned {len(results)} values for {len(outputs)} results"
                )
            values.update(zip(outputs, results, strict=True))
    graph.lint()
    return torch.fx.GraphModule(gm, graph)
