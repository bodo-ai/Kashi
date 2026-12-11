"""Alias analysis for rewriting FX operators that write to their arguments.

Used where such operators are replaced with functional forms (the importer and
:mod:`kashi.decompose`) and where they are restored (:mod:`kashi.mlir_to_fx`).
Graphs must use ATen ``OpOverload`` targets, whose schemas declare which
results are views.
"""

import operator
from collections.abc import Callable, Sequence

import torch
from torch.utils import _pytree as pytree


def is_view(node: torch.fx.Node) -> bool:
    """Whether ``node`` shares storage with its first argument.

    Covers every ATen op whose schema marks its result as a read-only alias of
    its input (view, slice, select, unsqueeze, transpose, expand, split, ...),
    ``getitem`` of such a multi-output view, and ``_unsafe_view``.
    """
    if node.op != "call_function" or not node.args:
        return False
    target = node.target
    if target is operator.getitem:
        return isinstance(node.args[0], torch.fx.Node) and is_view(node.args[0])
    if target is torch.ops.aten._unsafe_view.default:
        return True
    if not isinstance(target, torch._ops.OpOverload):
        return False
    returns = target._schema.returns
    alias = returns[0].alias_info if returns else None
    return alias is not None and not alias.is_write


def view_sources(node: torch.fx.Node) -> list[torch.fx.Node]:
    """The node ``node`` is a view of, if any (see ``is_view``)."""
    return [node.args[0]] if is_view(node) else []


# ATen ops that are not composite but return their input's storage without
# declaring it.
_UNDECLARED_VIEWS = frozenset(
    {"aten::_unsafe_view", "aten::unsafe_split", "aten::unsafe_split_with_sizes"}
)
# Composite ATen ops whose result is always new storage.
_FRESH_COMPOSITES = frozenset({"aten::linear", "aten::matmul", "aten::rms_norm"})


def possible_sources(node: torch.fx.Node) -> list[torch.fx.Node]:
    """The inputs whose storage ``node`` may share, declared or not.

    PyTorch checks that non-composite ATen kernels declare their aliases, with
    the exceptions above. Composite ones are not checked, and some return an
    input unchanged (``type_as``, ``dropout`` when not training,
    ``broadcast_tensors``, ...). Unless known to be safe, they may share any
    input's storage. Custom operators are trusted to declare their aliases.
    """
    if node.op != "call_function":
        return []
    if is_view(node):
        return [node.args[0]]
    target = node.target
    if target is operator.getitem:
        source = node.args[0]
        is_alias = isinstance(source, torch.fx.Node) and possible_sources(source)
        return [source] if is_alias else []
    if not isinstance(target, torch._ops.OpOverload):
        return []
    schema = target._schema
    if not any("Tensor" in str(result.type) for result in schema.returns):
        return []
    declared = any(result.alias_info is not None for result in schema.returns)
    undeclared = schema.name in _UNDECLARED_VIEWS or (
        target.namespace == "aten"
        and schema.name not in _FRESH_COMPOSITES
        and torch._C._dispatch_has_kernel_for_dispatch_key(
            target.name(), "CompositeImplicitAutograd"
        )
    )
    return list(node.all_input_nodes) if declared or undeclared else []


_Sources = Callable[[torch.fx.Node], list[torch.fx.Node]]


def _bases(node: torch.fx.Node, sources: _Sources) -> set[torch.fx.Node]:
    """The nodes that own the storage ``node`` can share, or ``node`` itself."""
    found, seen, pending = set(), {node}, [node]
    while pending:
        current = pending.pop()
        parents = sources(current)
        if not parents:
            found.add(current)
        new = set(parents) - seen
        seen |= new
        pending.extend(new)
    return found


def shares_graph_input(node: torch.fx.Node) -> bool:
    """Whether ``node`` may share storage with a graph input (see
    ``possible_sources``)."""
    return any(base.op == "placeholder" for base in _bases(node, possible_sources))


# Split results share storage even when their logical tensor elements are
# disjoint. A raw-pointer kernel can write into another piece's elements.
_SPLIT_OPS = frozenset(
    {torch.ops.aten.split.Tensor, torch.ops.aten.split_with_sizes.default}
)


def is_split_view(node: torch.fx.Node) -> bool:
    """Whether a tensor is a split piece or a declared view of one."""
    while is_view(node):
        node = node.args[0]
        if node.target in _SPLIT_OPS:
            return True
    return False


def check_aliases(
    mutated, op, tag, position, op_position, sources: _Sources = view_sources
):
    """Reject writes still observable through a graph input or another alias.

    ``sources`` gives the inputs whose storage a node shares.
    """
    bases = _bases(mutated, sources)
    for base in bases:
        if base.op == "placeholder":
            raise NotImplementedError(
                f"{tag} mutates a graph input {base.name}: {op.format_node()}"
            )
    aliases, pending = set(bases), list(bases)
    while pending:
        for user in pending.pop().users:
            if user not in aliases and sources(user):
                aliases.add(user)
                pending.append(user)
    for alias in aliases:
        for user in alias.users:
            # Making a view reads nothing. Other aliases may copy or write.
            if user in aliases and is_view(user):
                continue
            if position.get(user, op_position) > op_position:
                raise NotImplementedError(
                    f"{tag} writes {mutated.name}, but {user.name} reads an alias "
                    f"of it ({alias.name}) after the call: {op.format_node()}"
                )


def check_in_place(
    graph: torch.fx.Graph,
    op: torch.fx.Node,
    mutated: Sequence[torch.fx.Node],
    tag: str,
) -> None:
    """Check that ``op`` can write its operands ``mutated`` in place.

    Reads of the new values must not be uses of ``mutated``. Reject reads of
    these nodes or overlapping aliases after ``op``, writes to graph inputs,
    and writes overlapping another operand. Undeclared aliases count (see
    ``possible_sources``), so some safe graphs are rejected too.
    """
    operands = [
        arg
        for arg in pytree.tree_leaves((op.args, op.kwargs))
        if isinstance(arg, torch.fx.Node)
    ]
    bases = [_bases(operand, possible_sources) for operand in operands]
    for node in mutated:
        # Count operands, not nodes: one node can be passed twice.
        own = _bases(node, possible_sources)
        overlapping = sum(not own.isdisjoint(other) for other in bases)
        if overlapping > 1:
            raise NotImplementedError(
                f"{tag} writes {node.name}, which shares storage with another "
                f"operand: {op.format_node()}"
            )
    position = {node: i for i, node in enumerate(graph.nodes)}
    for node in mutated:
        check_aliases(node, op, tag, position, position[op], possible_sources)
