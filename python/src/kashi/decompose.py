"""Opt-in decomposition of vLLM custom operators into ATen operators.

vLLM's ``_C`` operators write their results into argument buffers instead of
returning them. Each decomposition emits ATen nodes computing the new values,
then redirects reads of a mutated argument that follow the call to its new
value. Writes that would be observable through another alias are rejected.
For already-functional Kashi ops, replace the result or its tuple projections
instead of redirecting reads of the original input tensors.

Every emitted node records which call it came from under
``meta[DECOMPOSED_FROM_KEY]`` (for example ``"_C.rms_norm#2"``); the importer
turns that into an MLIR ``NameLoc`` so later IREE passes can still group them.
"""

import math
import operator
from collections import Counter
from collections.abc import Callable
from contextlib import nullcontext

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.utils import _pytree as pytree

from kashi.aliasing import check_aliases, check_in_place

DECOMPOSED_FROM_KEY = "kashi_decomposed_from"

aten = torch.ops.aten


class _Emitter:
    """Insert tagged ATen nodes, with FakeTensor metadata, before a custom op."""

    def __init__(self, graph: torch.fx.Graph, before: torch.fx.Node, tag: str):
        self.graph = graph
        self.before = before
        self.tag = tag
        # Use the graph's mode, not a Dynamo TracingContext's mode. Even a
        # factory with no tensor operands must not allocate on the real device.
        self.fake_mode = next(
            (
                value.fake_mode
                for node in before.all_input_nodes
                if isinstance(value := node.meta["val"], FakeTensor)
            ),
            None,
        )

    def __call__(self, target: torch._ops.OpOverload, *args, **kwargs) -> torch.fx.Node:
        with self.graph.inserting_before(self.before):
            node = self.graph.call_function(target, args, kwargs)
        values, keywords = pytree.tree_map_only(
            torch.fx.Node, lambda n: n.meta["val"], (args, kwargs)
        )
        with self.fake_mode if self.fake_mode else nullcontext():
            node.meta["val"] = target(*values, **keywords)
        node.meta[DECOMPOSED_FROM_KEY] = self.tag
        return node


# Rules receive the call's arguments by position, with defaults filled in.
# Argument names are not stable: vLLM's CPU build calls the output buffer
# "out" where the CUDA build calls it "result".
_Rule = Callable[[_Emitter, list], dict[torch.fx.Node, torch.fx.Node]]


def _rms_norm(emit: _Emitter, args: list) -> dict:
    """_C.rms_norm(result, x, weight, eps) replaced with aten rms_norm."""
    result, x, weight, epsilon = args
    normalized = [x.meta["val"].shape[-1]]
    return {result: emit(aten.rms_norm.default, x, normalized, weight, epsilon)}


def _fused_add_rms_norm(emit: _Emitter, args: list) -> dict:
    """_C.fused_add_rms_norm(x, residual, weight, eps) replaced with
    summed = x + residual, then normed = rms_norm(summed, weight, eps).
    """
    x, residual, weight, epsilon = args
    summed = emit(aten.add.Tensor, x, residual)
    normalized = [x.meta["val"].shape[-1]]
    return {
        x: emit(aten.rms_norm.default, summed, normalized, weight, epsilon),
        residual: summed,
    }


def _silu_and_mul(emit: _Emitter, args: list) -> dict:
    """kashi.silu_and_mul(x, size) replaced with silu(x[..., :d]) * x[..., d:]."""
    x, _size = args
    half = x.meta["val"].shape[-1] // 2
    gate = emit(aten.slice.Tensor, x, -1, 0, half)
    up = emit(aten.slice.Tensor, x, -1, half, 2 * half)
    return {emit.before: emit(aten.mul.Tensor, emit(aten.silu.default, gate), up)}


def _vllm_rms_norm(emit: _Emitter, args: list) -> dict:
    """Preserve vLLM's cast to the weight dtype before the scale multiply."""
    x, weight, epsilon, variance_size = args
    dtype = x.meta["val"].dtype
    wide = x if dtype == torch.float32 else emit(aten.to.dtype, x, torch.float32)
    reduced = (
        wide
        if variance_size is None
        else emit(aten.slice.Tensor, wide, -1, 0, variance_size)
    )
    squared = emit(aten.pow.Tensor_Scalar, reduced, 2)
    mean = emit(aten.mean.dim, squared, [-1], True)
    inverse = emit(aten.rsqrt.default, emit(aten.add.Scalar, mean, epsilon))
    scaled = emit(aten.mul.Tensor, wide, inverse)
    if weight is not None:
        weight_dtype = weight.meta["val"].dtype
        if scaled.meta["val"].dtype != weight_dtype:
            scaled = emit(aten.to.dtype, scaled, weight_dtype)
        scaled = emit(aten.mul.Tensor, scaled, weight)
    if scaled.meta["val"].dtype != dtype:
        scaled = emit(aten.to.dtype, scaled, dtype)
    return {emit.before: scaled}


def _columns(emit, reference, start, end):
    """Create cache or channel indices on the captured tensor's device."""
    return emit(
        aten.arange.start_step,
        start,
        end,
        1,
        dtype=torch.long,
        device=reference.meta["val"].device,
    )


def _rope_factors(emit, positions, cache, head_size, *, native=False):
    """Split the cache row selected for each token into cosine and sine."""
    width = cache.meta["val"].shape[-1]
    if not 0 < width <= head_size or width % 2:
        raise NotImplementedError(
            f"invalid rotary width {width} for head size {head_size}"
        )
    table = (
        emit(aten.index_select.default, cache, 0, positions)
        if native
        else emit(aten.index.Tensor, cache, [positions])
    )
    return width, (
        emit(aten.slice.Tensor, table, -1, 0, width // 2),
        emit(aten.slice.Tensor, table, -1, width // 2, width),
    )


def _tuple_results(op, results):
    """Replace the live projections of a tuple-valued rotary call."""
    for user in op.users:
        if user.target is not operator.getitem or not isinstance(user.args[1], int):
            raise NotImplementedError(
                f"unsupported rotary result use: {user.format_node()}"
            )
    return {user: results[user.args[1]] for user in op.users}


def _rotary_embedding(emit: _Emitter, args: list) -> dict:
    """Rotate legacy in-place Q and K with ordinary RoPE factors."""
    positions, query, key, head_size, cache, is_neox, rope_dim_offset, inverse = args
    if not is_neox or rope_dim_offset != 0 or inverse or key is None:
        raise NotImplementedError("unsupported _C.rotary_embedding variant")
    width, factors = _rope_factors(emit, positions, cache, head_size)
    q, k = _rotate_heads(emit, (query, key), factors, head_size, width, is_neox)
    return {query: q, key: k}


def _token_count(emit, query):
    """Use Dynamo's runtime size input instead of reading the normalized Q."""
    count = query.meta["val"].shape[0]
    if isinstance(count, torch.SymInt):
        for node in emit.graph.find_nodes(op="placeholder"):
            size = node.meta["val"]
            # Compare expressions without adding a shape guard. The positions
            # buffer can have a different size and still must be truncated.
            if isinstance(size, torch.SymInt) and size.node.expr == count.node.expr:
                return node
    return emit(aten.sym_size.int, query, 0)


def _vllm_rotary_embedding(emit: _Emitter, args: list) -> dict:
    """Lower vLLM IR's ordinary rotary op without depending on its provider."""
    positions, query, key, head_size, cache, is_neox = args
    op = emit.before
    if op.target._schema.is_mutable:
        # maybe_inplace donates Q and K. The functional rewrite must not hide
        # writes observable through either input or an alias of it.
        check_in_place(emit.graph, op, (query, key), "vllm_ir.rotary_embedding")
    batched_positions = positions.meta["val"].ndim != 1
    if not batched_positions:
        positions = emit(aten.slice.Tensor, positions, 0, 0, _token_count(emit, query))
    else:
        positions = emit(aten.reshape.default, positions, [-1])
    width, factors = _rope_factors(emit, positions, cache, head_size, native=True)
    results = _rotate_heads(
        emit,
        (query, key),
        factors,
        head_size,
        width,
        is_neox,
        cast_factors=True,
        batched_positions=batched_positions,
    )
    return _tuple_results(op, results)


def _mrope(emit: _Emitter, args: list) -> dict:
    """Decompose functional MRoPE into a shared factor lookup and two rotations.

    The three position rows select time, height, and width cache rows for
    each token. Only the leading ``rotary_dim`` channels of each head rotate.
    Return replacements for the two FX tuple projections made by the importer.
    """
    # Example (abridged normalized FX IR): Q has shape [T,16] (two 8-channel
    # heads), K is [T,8], and %pos is [3,T]. The first 6 channels of each
    # head rotate. The [P,6] cache stores 3 cosines then 3 sines per row.
    #
    # Before: the importer has already functionalized the in-place vLLM call.
    #   %qk = kashi.mrope(%pos, %q, %k, %cache, 8, 6, 1, 1, 1, True, True)
    #   %q_out = getitem(%qk, 0)
    #   %k_out = getitem(%qk, 1)
    #
    # After: select a position axis per frequency, then gather the two factor
    # tables once for both Q and K. For these interleaved sections, frequencies
    # 0, 1, 2 use the time, height, and width positions, respectively.
    #   %th = aten.where.self(%use_height, %height, %time)
    #   %rows = aten.where.self(%use_width, %width, %th)  # [T,3]
    #   %cos = aten.index.Tensor(%cache, [%rows, %cols_0_to_2])  # [T,3]
    #   %sin = aten.index.Tensor(%cache, [%rows, %cols_3_to_5])  # [T,3]
    #   %cos_b = aten.unsqueeze(%cos, -2)  # [T,1,3], broadcasts over heads
    #   %sin_b = aten.unsqueeze(%sin, -2)
    #   %heads = aten.view(%q, [-1, 2, 8])
    #   %c = aten.index_select(%cos_b, -1, %pair)
    #   %s = aten.index_select(%sin_b, -1, %pair)
    #   %other = aten.index_select(%heads, -1, %partner)
    #   %cross = aten.mul.Tensor(%other, %s)
    #   %neg = aten.neg(%cross)
    #   %signed = aten.where.self(%first, %neg, %cross)
    #   %direct = aten.mul.Tensor(%heads, %c)
    #   %rot = aten.add.Tensor(%direct, %signed)
    #   %out = aten.where.self(%active, %rot, %heads)
    #   %q_out = aten.view(%out, [-1, 16])
    # K uses the same factors with one head. The derived NeoX indices are
    # %pair = [0,1,2,0,1,2,2,2] and %partner = [3,4,5,0,1,2,2,2].
    # %first negates the cross term for lanes 0–2. The last two index entries
    # are clamped to valid reads; %active selects the unchanged input there.
    # This produces a full-head value without concatenating rotated slices.
    positions, query, key, cache, head_size, rotary_dim, t, h, w, interleaved, neox = (
        args
    )
    half = rotary_dim // 2

    freq = _columns(emit, positions, 0, half)
    if interleaved:
        # Select the position axis before the cache lookup, so the other
        # axes' factors never need to be gathered and assembled with copies.
        lane = emit(aten.remainder.Scalar, freq, 3)
        use_height = emit(
            aten.bitwise_and.Tensor,
            emit(aten.eq.Scalar, lane, 1),
            emit(aten.lt.Scalar, freq, 3 * h),
        )
        use_width = emit(
            aten.bitwise_and.Tensor,
            emit(aten.eq.Scalar, lane, 2),
            emit(aten.lt.Scalar, freq, 3 * w),
        )
    else:
        use_height = emit(aten.ge.Scalar, freq, t)
        use_width = emit(aten.ge.Scalar, freq, t + h)

    time, height, width = (
        emit(aten.unsqueeze.default, emit(aten.select.int, positions, 0, axis), -1)
        for axis in range(3)
    )
    row = emit(aten.where.self, use_height, height, time)
    row = emit(aten.where.self, use_width, width, row)
    cos = emit(aten.index.Tensor, cache, [row, freq])
    sin = emit(
        aten.index.Tensor, cache, [row, _columns(emit, positions, half, rotary_dim)]
    )
    return _tuple_results(
        emit.before,
        _rotate_heads(emit, (query, key), (cos, sin), head_size, rotary_dim, neox),
    )


def _rotate_heads(
    emit,
    values,
    factors,
    head_size,
    rotary_dim,
    neox,
    *,
    cast_factors=False,
    batched_positions=False,
):
    """Emit identical indexed rotation for single- and multi-axis factors."""
    cos, sin = (emit(aten.unsqueeze.default, factor, -2) for factor in factors)
    # In a batched ordinary call, the position rows count all sequence tokens
    # (batch × sequence), not just the first activation dimension.
    tokens = emit(aten.sym_size.int, cos, 0) if batched_positions else None
    half = rotary_dim // 2
    # Every output lane uses its own value and its partner's. Tail lanes
    # select the input unchanged; clamp their unused gathers to valid pairs
    # even when an odd head size leaves the final lane without a partner.
    lanes = _columns(emit, cos, 0, head_size)
    partial = rotary_dim < head_size
    active = emit(aten.lt.Scalar, lanes, rotary_dim) if partial else None
    rotated_lane = (
        emit(aten.clamp_max.default, lanes, rotary_dim - 1) if partial else lanes
    )
    if neox:
        first = emit(aten.lt.Scalar, rotated_lane, half)
        lower = emit(aten.sub.Scalar, rotated_lane, half)
        upper = emit(aten.add.Scalar, rotated_lane, half)
        pair_index = emit(aten.where.self, first, rotated_lane, lower)
    else:
        first = emit(aten.eq.Scalar, emit(aten.remainder.Scalar, rotated_lane, 2), 0)
        lower = emit(aten.sub.Scalar, rotated_lane, 1)
        upper = emit(aten.add.Scalar, rotated_lane, 1)
        pair_index = emit(aten.floor_divide.Scalar, rotated_lane, 2)
    partner_index = emit(aten.where.self, first, upper, lower)

    def rotate(value):
        if tokens is None:
            tail = value.meta["val"].shape[1:]
            shape = [-1, *tail]
            heads_shape = [-1, math.prod(tail) // head_size, head_size]
        else:
            shape = [
                emit(aten.sym_size.int, value, dim)
                for dim in range(value.meta["val"].ndim)
            ]
            heads_shape = [tokens, -1, head_size]
        heads = emit(aten.view.default, value, heads_shape)
        # Keep the factor reads after the head view. The view can split the
        # graph, and its segment needs the compact tables, not expanded lanes.
        dtype = value.meta["val"].dtype
        lane_cos, lane_sin = (
            emit(
                aten.index_select.default,
                emit(aten.to.dtype, factor, dtype)
                if cast_factors and factor.meta["val"].dtype != dtype
                else factor,
                -1,
                pair_index,
            )
            for factor in (cos, sin)
        )
        partner = emit(aten.index_select.default, heads, -1, partner_index)
        cross = emit(aten.mul.Tensor, partner, lane_sin)
        signed_cross = emit(
            aten.where.self, first, emit(aten.neg.default, cross), cross
        )
        result = emit(
            aten.add.Tensor, emit(aten.mul.Tensor, heads, lane_cos), signed_cross
        )
        if active is not None:
            result = emit(aten.where.self, active, result, heads)
        return emit(aten.view.default, result, shape)

    return tuple(rotate(value) for value in values)


_DECOMPOSITIONS: dict[str, _Rule] = {
    "_C::rms_norm": _rms_norm,
    "_C::fused_add_rms_norm": _fused_add_rms_norm,
    "kashi::silu_and_mul": _silu_and_mul,
    "kashi::mrope": _mrope,
    "_C::rotary_embedding": _rotary_embedding,
    "vllm_ir::rotary_embedding": _vllm_rotary_embedding,
    "vllm_ir::rotary_embedding.maybe_inplace": _vllm_rotary_embedding,
    "vllm_ir::rms_norm": _vllm_rms_norm,
}

# Tags name the vLLM operator, not the functional version that replaced it.
_TAG_NAMES = {"kashi::silu_and_mul": "_C.silu_and_mul", "kashi::mrope": "vllm.mrope"}


def bind_arguments(node: torch.fx.Node) -> list:
    """Return a call's arguments in schema order, filling in defaults."""
    bound = []
    for i, argument in enumerate(node.target._schema.arguments):
        if i < len(node.args):
            bound.append(node.args[i])
        elif argument.name in node.kwargs:
            bound.append(node.kwargs[argument.name])
        else:
            bound.append(argument.default_value)
    return bound


def decompose_custom_ops(graph: torch.fx.Graph) -> None:
    """Rewrite supported vLLM custom ops in a normalized graph, in place.

    The graph must already contain ATen ``OpOverload`` targets with ``meta["val"]`` on
    every value node, as produced by the importer's normalization.
    """
    position = {node: i for i, node in enumerate(graph.nodes)}
    counts = Counter()
    for op in list(graph.nodes):
        if op.op != "call_function" or not isinstance(op.target, torch._ops.OpOverload):
            continue
        name = op.target.name()
        rule = _DECOMPOSITIONS.get(name)
        if rule is None:
            continue
        # Add tag to decomposed nodes indicating the operator they originated from, for
        # example: "_C.rms_norm#2" if the node originated from the 3rd rm_norm in the
        # graph. The FxImporter uses this tag to generate a NameLoc.
        tag = f"{_TAG_NAMES.get(name, name.replace('::', '.'))}#{counts[name]}"
        counts[name] += 1
        op_position = position[op]
        replacements = rule(_Emitter(graph, op, tag), bind_arguments(op))
        for mutated, value in replacements.items():
            old, new = mutated.meta["val"], value.meta["val"]
            if old.shape != new.shape or old.dtype != new.dtype:
                raise NotImplementedError(
                    f"{tag} result {tuple(new.shape)}/{new.dtype} does not match "
                    f"{mutated.name} {tuple(old.shape)}/{old.dtype}"
                )
            if mutated is op:
                op.replace_all_uses_with(value)
                continue
            if mutated in op.users:
                # This is a projection of a tuple-valued op. Its rule has
                # already checked any writes to the original operands.
                mutated.replace_all_uses_with(value)
                graph.erase_node(mutated)
                continue
            mutated.replace_all_uses_with(
                value,
                delete_user_cb=lambda user, at=op_position: position.get(user, at) > at,
            )
            check_aliases(mutated, op, tag, position, op_position)
        graph.erase_node(op)
