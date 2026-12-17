from copy import deepcopy
from dataclasses import dataclass

import torch
from iree.compiler import ir
from torch.utils import _pytree as pytree

from kashi import decompose
from kashi.importer import (
    _SOURCE_ID,
    _SOURCE_OWNER,
    _is_impure,
    _normalize_meta,
    _promote_iree_op,
)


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
        rules = {
            name: decompose._DECOMPOSITIONS[name]
            for name in ("_C::rms_norm", "_C::fused_add_rms_norm")
        }
        decompose._decompose(graph, rules)
        graph.eliminate_dead_code(is_impure_node=_is_impure)
    _promote_iree_op(graph, sigmoid)
    graph.lint()
    return torch.fx.GraphModule(gm, graph)


@dataclass(frozen=True)
class _Invocation:
    symbol: str
    inputs: tuple[torch.fx.Node, ...]
    outputs: tuple[torch.fx.Node, ...]
    members: frozenset[torch.fx.Node]


def _source_node(op, nodes, index):
    if not 0 <= index < len(nodes) or nodes[index].op in ("output", "placeholder"):
        raise RuntimeError(f"Invalid FX source ID {index} on {op.operation.name}")
    return nodes[index]


def _bindings(op, nodes):
    if _SOURCE_ID not in op.attributes:
        return {}
    indices = ir.DenseI64ArrayAttr(op.attributes[_SOURCE_ID])
    result = {}
    for value, index in zip(op.results, indices, strict=True):
        if index == -1:
            continue
        result[value] = _source_node(op, nodes, index)
    return result


def _insertion_point(call, nodes, positions):
    first = min(positions[node] for node in call.members)
    last = max(positions[node] for node in call.members)
    start = max((positions[node] + 1 for node in call.inputs), default=first)
    start = max(start, first)
    if start > last:
        raise RuntimeError(
            f"Unscheduled input for @{call.symbol} at {nodes[first].name}"
        )
    for node in nodes[first:last]:
        if node not in call.members and _is_impure(node):
            raise RuntimeError(f"@{call.symbol} crosses effect at {node.name}")
    anchor = next(node for node in nodes[start : last + 1] if node in call.members)
    for node in call.members:
        for user in node.users:
            if user in call.members:
                continue
            if node not in call.outputs:
                raise RuntimeError(f"@{call.symbol} omits live FX result {node.name}")
            if positions[user] <= positions[anchor]:
                raise RuntimeError(f"@{call.symbol} runs after consumer {user.name}")
    return anchor


def _plan(gm, block, functions, handlers):
    nodes = list(gm.graph.nodes)
    positions = {node: i for i, node in enumerate(nodes)}
    placeholders = gm.graph.find_nodes(op="placeholder")
    if len(block.arguments) != len(placeholders):
        raise RuntimeError("Driver argument count does not match source FX inputs")
    sources = dict(zip(block.arguments, placeholders, strict=True))
    schedule = {}
    covered = set()
    for op in block.operations:
        if op.operation.name != "func.call":
            sources.update(_bindings(op, nodes))
            continue
        symbol = ir.FlatSymbolRefAttr(op.attributes["callee"]).value
        if symbol not in functions or symbol not in handlers:
            raise RuntimeError(f"Missing compiled segment or handler for @{symbol}")
        body = functions[symbol].regions[0].blocks[0]
        returned = body.operations[-1].operands
        for actual, formal in ((op.operands, body.arguments), (op.results, returned)):
            if [v.type for v in actual] != [v.type for v in formal]:
                raise RuntimeError(f"Segment ABI mismatch for @{symbol}")
        local = {}
        owners = set()
        for member in body.operations:
            local.update(_bindings(member, nodes))
            if _SOURCE_OWNER in member.attributes:
                index = ir.IntegerAttr(member.attributes[_SOURCE_OWNER]).value
                owners.add(_source_node(member, nodes, index))
        try:
            inputs = tuple(sources[v] for v in op.operands)
            outputs = tuple(local[v] for v in returned)
        except KeyError as error:
            raise RuntimeError(
                f"Missing FX provenance for @{symbol}: {error}"
            ) from error
        members = frozenset(
            node for node in owners.union(local.values()) if node.op != "get_attr"
        )
        if not members or members & covered:
            raise RuntimeError(f"Missing or overlapping FX region for @{symbol}")
        call = _Invocation(symbol, inputs, outputs, members)
        schedule[_insertion_point(call, nodes, positions)] = call
        sources.update(zip(op.results, outputs, strict=True))
        covered.update(members)
    (output,) = gm.graph.find_nodes(op="output")
    expected = [
        node
        for node in pytree.tree_leaves(output.args[0])
        if isinstance(node, torch.fx.Node) and node in covered
    ]
    actual = [
        sources[value]
        for value in block.operations[-1].operands
        if sources.get(value) in covered
    ]
    if actual != expected:
        raise RuntimeError(
            f"Driver result {actual} does not match FX output {expected}"
        )
    return schedule


def _apply_plan(gm, schedule, handlers):
    covered = {node for call in schedule.values() for node in call.members}
    graph = torch.fx.Graph()
    values = {}
    for node in gm.graph.nodes:
        if node in schedule:
            call = schedule[node]
            args = [values[source] for source in call.inputs]
            results = handlers[call.symbol](graph, args)
            if len(results) != len(call.outputs):
                raise RuntimeError(
                    f"@{call.symbol} returned {len(results)} values for "
                    f"{len(call.outputs)} results"
                )
            values.update(zip(call.outputs, results, strict=True))
        elif node not in covered:
            values[node] = graph.node_copy(node, values.__getitem__)
    graph.lint()
    return torch.fx.GraphModule(gm, graph)
