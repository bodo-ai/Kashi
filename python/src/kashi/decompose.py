"""Opt-in decomposition of vLLM custom operators into ATen operators.

vLLM custom operators can hide several arithmetic steps behind one call. IREE
cannot combine those steps with neighboring computations unless they are
expressed as ATen operations, PyTorch's individual tensor operations.

Some operators write into argument buffers instead of returning values. Their
decompositions redirect only reads after the original write to a newly computed
value. An alias is another tensor handle sharing that buffer; if it could
observe a changed write, the rewrite is rejected. Already-functional Kashi ops
return new values instead of writing arguments. For those ops, replace the
result or its tuple selections, such as ``(query, key)[0]``, directly.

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
    """Insert tensor operations before ``before`` in ``graph``, tagged by origin.

    ``tag`` identifies the custom-op call being replaced. Each returned FX node
    also gets ``meta["val"]`` so the importer can determine its shape, element
    type, and storage layout. With FakeTensor inputs, these are metadata-only
    tensors: evaluating an operation determines its output properties without
    allocating its data or running a GPU kernel.
    """

    def __init__(self, graph: torch.fx.Graph, before: torch.fx.Node, tag: str):
        self.graph = graph
        self.before = before
        self.tag = tag
        # A tensor factory such as arange has no tensor argument from which to
        # inherit FakeTensor execution. Reuse an input's mode explicitly so it
        # does not allocate real GPU memory while constructing the graph.
        # Dynamo's enclosing tracing mode may differ from the one that owns
        # these inputs; mixing the modes would reject otherwise valid ops.
        self.fake_mode = next(
            (
                value.fake_mode
                for node in before.all_input_nodes
                if isinstance(value := node.meta["val"], FakeTensor)
            ),
            None,
        )

    def __call__(self, target: torch._ops.OpOverload, *args, **kwargs) -> torch.fx.Node:
        """Emit one call and derive its output metadata using the graph's mode."""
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
    """Normalize each last-axis vector while preserving vLLM's rounding points.

    ``args`` is (x, weight, epsilon, variance_size). Root-mean-square (RMS)
    normalization divides each feature by sqrt(mean(features**2) + epsilon),
    then optionally multiplies by a learned per-feature gain, ``weight``.
    ``epsilon`` prevents division by zero for an all-zero vector. Statistics
    use the last axis, or its first ``variance_size`` entries when supplied;
    that single scale still applies to every feature in the vector. Other
    axes identify independent vectors and are not reduced.

    Accumulate the statistics and apply the inverse RMS in FP32 (32-bit float).
    Before multiplying by a weight, cast to the WEIGHT dtype, then finally to
    the input dtype. For BF16 (16-bit bfloat floating point) weights, that first
    cast deliberately discards precision. Moving it after multiplication, or
    replacing this sequence with a normalization having different cast rules,
    changes the result even if the final tensor is still BF16.

    Assume the original call supplies a valid last-axis reduction width and a
    broadcast-compatible weight. Return the call-to-result FX replacement;
    the result retains x's shape and dtype, without writing x's storage.

    Example FX, with x:[T,2,8] and weight:[8] both BF16. T counts tokens, each
    containing two independent eight-feature vectors; 8 is the program's head
    width, not a width chosen by the decomposition. Scalar types abbreviated::

        Before:
          %out = vllm_ir.rms_norm(%x, %weight, 1e-6, None)
        After:
          %wide = aten.to.dtype(%x, torch.float32)
          %square = aten.pow.Tensor_Scalar(%wide, 2)
          %mean = aten.mean.dim(%square, [-1], True)  # [T,2,1]
          %inv = aten.rsqrt(aten.add.Scalar(%mean, 1e-6))
          %unit = aten.mul.Tensor(%wide, %inv)
          %rounded = aten.to.dtype(%unit, torch.bfloat16)
          %out = aten.mul.Tensor(%rounded, %weight)

    The constant -1 selects the last axis; True retains its length-one axis
    so the inverse RMS broadcasts over all eight features. With a non-None
    variance_size, a prefix slice precedes the square and reduction instead.
    """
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
    """Return (rotary width, (cosine factors, sine factors)) for ordinary RoPE.

    ``cache`` is [P,R]: P supported positions, each storing R/2 cosines then
    R/2 sines. The integer vector ``positions`` has one row index per token;
    gathering it yields two [T,R/2] tables for T tokens. Column i identifies
    one channel pair's rotation angle, not a head or a token. The same tables
    can therefore serve query/key tensors with different numbers of heads.

    R must be positive, even, and at most ``head_size``; reject other widths.
    Assume position indices are valid for the original call. ``native`` uses
    vLLM IR's one-dimensional index_select lookup rather than legacy advanced
    indexing, after the caller has truncated or flattened positions as needed.
    """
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
    """Replace legacy Q/K writes with indexed rotary position encoding (RoPE).

    Query/key are vectors that attention compares between tokens; each vector
    contains independent groups called heads. Rotate pairs in each head's
    cache-defined prefix using the position-dependent cosine/sine tables.
    NeoX pairs the first half of that prefix with its second half. A shorter
    cache width leaves the rest of the head unchanged; see ``_rotate_heads``
    and the MRoPE before/after example below for the emitted indexed arithmetic.

    ``args`` follows the legacy schema unpacked below. Return replacements for
    query and key; the outer pass redirects later reads and checks aliases.
    Reject non-NeoX pairing, a nonzero starting offset, inverse rotation, and
    a missing key rather than silently computing a different variant.
    """
    positions, query, key, head_size, cache, is_neox, rope_dim_offset, inverse = args
    if not is_neox or rope_dim_offset != 0 or inverse or key is None:
        raise NotImplementedError("unsupported _C.rotary_embedding variant")
    width, factors = _rope_factors(emit, positions, cache, head_size)
    q, k = _rotate_heads(emit, (query, key), factors, head_size, width, is_neox)
    return {query: q, key: k}


def _token_count(emit, query):
    """Return an FX value for the runtime number of query tokens.

    Prefer an existing symbolic-size input: adding a size query on normalized
    Q would introduce a driver boundary between normalization and rotation.
    Match its symbolic expression, not the trace's example integer; if no
    matching input exists, emit the necessary query instead. This count can
    differ from the length of vLLM's reusable positions buffer.
    """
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
    """Expose ordinary RoPE without selecting a vLLM execution provider.

    ``args`` is (positions, query, key, head_size, cache, is_neox). Unlike MRoPE,
    every channel pair uses the same position axis. A one-dimensional positions
    buffer may be longer than the active query; use only its first T entries.
    For batched positions [B,S], flatten them to T=B*S entries and interpret
    query/key as [T,heads,head_size] for rotation, then restore their shapes.
    B counts independent sequences and S counts tokens in each sequence.

    Both NeoX (opposite-half) and GPT-J (adjacent-channel) pairing are supported,
    as is a partial rotated prefix. Cast cache factors to each input's dtype
    BEFORE multiplication, matching native BF16 (16-bit bfloat) or FP16
    (16-bit half-precision) rounding rather than allowing an FP32 (32-bit float)
    cache to widen the arithmetic. Return replacements for the live query/key
    tuple selections; never overwrite their input buffers. The maybe_inplace
    variant can reuse those buffers, so reject it when dropping its writes
    would be visible through a graph input or another alias. As in the source
    operation, positions must index valid cache rows and inputs must contain
    whole, view-compatible heads; ``_rope_factors`` rejects invalid rotary widths.

    Abbreviated FX example with Q:[T,2,8], K:[T,1,8], an FP32 [P,4] cache,
    and BF16 Q/K. P is the number of cached positions; four rotated channels
    per eight-channel head use two cosine/sine pairs. The constants come from
    the source call::

        Before:
          %qk = vllm_ir.rotary_embedding(%pos, %q, %k, 8, %cache, True)
          %q_out = getitem(%qk, 0)
          %k_out = getitem(%qk, 1)
        After:
          %pos_t = aten.slice.Tensor(%pos, 0, 0, %T)
          %table = aten.index_select(%cache, 0, %pos_t)  # [T,4]
          %cos = aten.slice.Tensor(%table, -1, 0, 2)   # [T,2]
          %sin = aten.slice.Tensor(%table, -1, 2, 4)   # [T,2]
          %cos_b = aten.unsqueeze(%cos, -2)            # [T,1,2]
          %sin_b = aten.unsqueeze(%sin, -2)
          %heads = aten.view(%q, [-1, 2, 8])
          %cos_low = aten.to.dtype(%cos_b, torch.bfloat16)
          %c = aten.index_select(%cos_low, -1, %pair)
          %sin_low = aten.to.dtype(%sin_b, torch.bfloat16)
          %s = aten.index_select(%sin_low, -1, %pair)
          %other = aten.index_select(%heads, -1, %partner)
          %cross = aten.mul.Tensor(%other, %s)
          %neg = aten.neg(%cross)
          %signed = aten.where.self(%first, %neg, %cross)
          %direct = aten.mul.Tensor(%heads, %c)
          %rot = aten.add.Tensor(%direct, %signed)
          %out = aten.where.self(%active, %rot, %heads)
          %q_out = aten.view(%out, [-1, 2, 8])
          # K uses the same unsqueezed factors, with a [-1,1,8] head view
          # and final shape. There are no remaining getitem nodes.

    Here %T is a runtime size input or query.shape[0], not the positions-buffer
    length. %pair=[0,1,0,1,1,1,1,1] chooses a factor for each output channel;
    %partner=[2,3,0,1,1,1,1,1] chooses its paired input. %first negates the
    cross term for channels 0 and 1, and %active selects the unchanged input
    for channels 4-7. The clamped tail indices keep unused reads in bounds.
    In the batched case, reshape positions to [-1] instead of slicing; -1
    infers B*S from its element count and runtime shape queries restore Q/K.
    """
    positions, query, key, head_size, cache, is_neox = args
    op = emit.before
    if op.target._schema.is_mutable:
        # maybe_inplace may reuse Q/K storage ("donation"). The functional
        # rewrite must not hide writes observable through either input or alias.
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
    """Expose multimodal rotary position encoding (MRoPE) as tensor operations.

    Attention compares a query vector for an input item, or token, with key
    vectors for other tokens. Each vector is divided into independently used
    groups called heads. Rotary position encoding adds location information by
    rotating pairs of numeric components (channels) within each head. MRoPE
    chooses a time, image-row, or image-column position for each rotated pair,
    allowing a token to represent a location in text, an image, or a video.

    ``args`` follows the functional ``kashi.mrope`` schema. ``positions`` is
    [3, T]: its rows give time, height, and width coordinates for T tokens.
    Query and key have T leading rows; their remaining dimensions contain whole
    heads of ``head_size`` channels. They may have different head counts.
    ``cache`` is [P, rotary_dim]: P possible positions, with rotary_dim / 2
    cosines followed by as many sines per row. A frequency index identifies
    the cosine/sine pair used to rotate one pair of channels.

    As in the original vLLM call, assume a positive, even ``rotary_dim`` no
    larger than ``head_size``, valid position indices, and fixed non-token
    dimensions divisible into heads. Section sizes t, h, w count frequency
    pairs and sum to rotary_dim / 2. ``interleaved`` selects alternating axes
    rather than consecutive sections. ``neox`` pairs channels in opposite
    halves of the rotated prefix; the alternative, GPT-J, pairs neighbors.

    The axis selection and rotation equations follow vLLM's
    ``_triton_mrope_forward`` and ``apply_interleaved_rope``:
    https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/rotary_embedding/mrope.py

    Select cache rows before loading factors, sharing one lookup computation
    between query and key. Produce each complete head directly rather than
    concatenating rotated slices: this exposes indexing and arithmetic that
    IREE may combine in a kernel. Channels beyond ``rotary_dim`` are selected
    from the original input, preserving even NaNs and signed zeros unchanged.
    Return a mapping from the importer's query/key tuple-selection nodes to
    their replacement FX nodes; this function does not mutate those inputs.
    """
    # Example (abridged FX graph): T is the token count; Q has two heads of
    # eight channels, K has one. Only the first six channels of each head
    # rotate. The [P,6] cache stores three cosines then three sines per position.
    #
    # Before: functionalization has changed argument writes into tuple results.
    #   %qk = kashi.mrope(%pos, %q, %k, %cache, 8, 6, 1, 1, 1, True, True)
    #   %q_out = getitem(%qk, 0)  // [T,16]
    #   %k_out = getitem(%qk, 1)  // [T,8]
    #
    # After: select a position axis per frequency, then load factors once for
    # both Q and K. Here frequencies 0,1,2 use time,height,width respectively.
    #   %th = aten.where.self(%use_height, %height, %time)
    #   %rows = aten.where.self(%use_width, %width, %th)  // [T,3]
    #   %cos = aten.index.Tensor(%cache, [%rows, %cols_0_to_2])  // [T,3]
    #   %sin = aten.index.Tensor(%cache, [%rows, %cols_3_to_5])  // [T,3]
    #   %cos_b = aten.unsqueeze(%cos, -2)  // [T,1,3], shared across heads
    #   %sin_b = aten.unsqueeze(%sin, -2)
    #   %heads = aten.view(%q, [-1, 2, 8])  // [tokens, heads, channels]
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
    # K uses the same factors with one head. For NeoX pairing, channels 0 and
    # 3 rotate together, as do 1 and 4, and 2 and 5. Thus the index vectors are
    # %pair = [0,1,2,0,1,2,2,2] and %partner = [3,4,5,0,1,2,2,2].
    # %first negates the cross term for channels 0-2. The final two entries
    # merely keep reads in bounds; %active selects the unchanged input there.
    positions, query, key, cache, head_size, rotary_dim, t, h, w, interleaved, neox = (
        args
    )
    half = rotary_dim // 2

    freq = _columns(emit, positions, 0, half)
    if interleaved:
        # Choose an axis before loading the cache, rather than loading all
        # three axes and discarding two values per frequency. Height occupies
        # indices 1,4,7,... up to its section limit; width uses 2,5,8,... .
        # Remaining frequencies use time. With sections [2,1,1], for example,
        # the four factor pairs select [time, height, width, time].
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
        # Consecutive sections select time for [0,t), height for [t,t+h),
        # and width for [t+h,t+h+w); the width choice overrides height.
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
    """Emit identical indexed rotation for single- and multi-axis factors.

    ``values`` contains query/key tensors whose features form whole heads of
    ``head_size`` channels (numeric components). ``factors`` holds [T,R/2]
    cosine and sine tables, where T counts tokens and R is ``rotary_dim``.
    Adding a length-one head axis lets every head of a token share its factors.
    Rotate pairs in the first R channels, leaving the tail intact. ``neox``
    pairs opposite halves; otherwise pairs are adjacent. For each pair (a, b),
    emit (a*cos - b*sin, b*cos + a*sin) using the supplied tables.

    Return one FX tensor node per input with its original shape. With
    ``cast_factors``, round factors to each input's dtype before multiplication;
    otherwise retain the supplied factor dtype and normal ATen promotion.
    ``batched_positions`` counts flattened batch/sequence tokens from the
    factors rather than the first activation dimension. Assume a positive,
    even R <= head_size, matching factor/token counts, and view-compatible
    inputs with whole heads; the original call defines those constraints.
    The complete indexed before/after example is at the MRoPE call site above.
    """
    cos, sin = (emit(aten.unsqueeze.default, factor, -2) for factor in factors)
    # In a batched ordinary call, the position rows count all sequence tokens
    # (batch × sequence), not just the first activation dimension.
    tokens = emit(aten.sym_size.int, cos, 0) if batched_positions else None
    half = rotary_dim // 2
    # Here a lane is a channel index, not a GPU thread. Each rotated output
    # reads its own channel and the other member of its pair. The tail outside
    # rotary_dim must stay unchanged, but where/select still evaluates both
    # candidate expressions. Clamp tail indices before their otherwise-unused
    # reads so an odd head size cannot cause an out-of-bounds partner access.
    lanes = _columns(emit, cos, 0, head_size)
    partial = rotary_dim < head_size
    active = emit(aten.lt.Scalar, lanes, rotary_dim) if partial else None
    rotated_lane = (
        emit(aten.clamp_max.default, lanes, rotary_dim - 1) if partial else lanes
    )
    if neox:
        # Pair i with i + half in the rotated prefix's first half, and reverse
        # the direction in its second half. Both use factor number i % half.
        first = emit(aten.lt.Scalar, rotated_lane, half)
        lower = emit(aten.sub.Scalar, rotated_lane, half)
        upper = emit(aten.add.Scalar, rotated_lane, half)
        pair_index = emit(aten.where.self, first, rotated_lane, lower)
    else:
        # Adjacent pairs (0,1), (2,3), ... share factor floor(channel / 2).
        first = emit(aten.eq.Scalar, emit(aten.remainder.Scalar, rotated_lane, 2), 0)
        lower = emit(aten.sub.Scalar, rotated_lane, 1)
        upper = emit(aten.add.Scalar, rotated_lane, 1)
        pair_index = emit(aten.floor_divide.Scalar, rotated_lane, 2)
    partner_index = emit(aten.where.self, first, upper, lower)

    def rotate(value):
        """Return the rotated value in its original shape, keeping tokens dynamic."""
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
        # Interpret the data as [tokens, independent heads, channels per head].
        # Indexing each output channel's factor and partner in this form avoids
        # separate slice results and concatenation buffers. This representation
        # permits IREE to combine the indexing and arithmetic when legal;
        # it does not itself guarantee that the operations become one kernel.
        # Keep factor reads after the head view so a segment cut at that view
        # passes compact factor tables rather than expanded per-channel values.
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
    """Rewrite supported vLLM calls in ``graph`` in place; return None.

    The graph must already contain ATen ``OpOverload`` targets with shape/type
    metadata in ``meta["val"]`` on every value node, as produced by importer
    normalization. A replacement must retain the old shape and element type.
    For an argument-writing call, only later reads see the replacement value;
    alias checks reject writes observable through other tensor handles.
    Already-functional calls instead replace their results or tuple selections
    directly, because those values do not exist before the original call.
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
                # This is a tuple selection such as getitem(mrope_result, 0),
                # not an argument buffer. Its value exists only after the
                # call, so replace every use. The importer or decomposition
                # rule has already checked any writes to the original inputs.
                mutated.replace_all_uses_with(value)
                graph.erase_node(mutated)
                continue
            mutated.replace_all_uses_with(
                value,
                delete_user_cb=lambda user, at=op_position: position.get(user, at) > at,
            )
            check_aliases(mutated, op, tag, position, op_position)
        graph.erase_node(op)
