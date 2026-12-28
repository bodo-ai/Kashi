# Optional custom-op decomposition for the IREE backend

## Intent

`scripts/compile_qwen3_iree.py` sends vLLM's Dynamo graph through
`kashi.iree_backend.compile_iree_fx`. Each vLLM custom op is imported as an
opaque `torch.operator`, and `partition_at_custom_ops` starts a new IREE
segment at each one. This change adds an opt-in mode that rewrites the simple
custom ops into ATen ops before MLIR import, so IREE can see and compile their
math.

Every MLIR op produced from one decomposed call carries metadata naming the
original custom op and the specific call it came from. Nothing reads this
metadata yet. It exists so that later IREE passes can still tell "these ops
used to be one `_C.rms_norm`".

## Goals

- An opt-in switch, off by default:
  - `compile_iree_fx(..., decompose_custom_ops=False)`
- Decompose these Qwen3 and Qwen3.8 custom ops:

  | Custom op | Schema (mutated args marked `!`) | Replacement |
  |---|---|---|
  | `_C.rms_norm` | `(result!, input, weight?, epsilon)` | `aten.rms_norm(input, [input.shape[-1]], weight, epsilon)` |
  | `_C.fused_add_rms_norm` | `(input!, residual!, weight?, epsilon)` | `residual' = input + residual`; `input' = aten.rms_norm(residual', ...)` |
  | `_C.rotary_embedding` | `(positions, query!, key!?, head_size, cos_sin_cache, is_neox, rope_dim_offset=0, inverse=False)` | Shared cosine/sine lookup and indexed NeoX channel-pair rotation; channels beyond the cache-defined rotary width remain unchanged |
  | `vllm.mrope` | `(positions, query!, key!, cos_sin_cache, head_size, rotary_dim, section_t, section_h, section_w, interleaved, is_neox_style)` | Shared time/height/width factor lookup, then pairwise position-dependent rotation of query and key components; components beyond `rotary_dim` remain unchanged |
  | `_C.silu_and_mul` | `(result!, input)` | `silu(input[..., :d]) * input[..., d:]` |
  | `vllm_ir.rms_norm` | `(input, weight?, epsilon, variance_size?) -> output` | FP32 root-mean-square statistics and scaling, cast to weight dtype before the optional gain multiplication, then cast to input dtype |
  | `vllm_ir.rotary_embedding` and `.maybe_inplace` | `(positions, query, key, head_size, cos_sin_cache, is_neox) -> (query_out, key_out)` | Indexed full- or partial-head rotation with factors cast to each input's dtype before multiplication; `.maybe_inplace` can overwrite query/key and needs the same observable-write checks |

- Tag every op from a decomposition with its origin, so the tag survives
  into IREE's later IR.

`_C.silu_and_mul` is functionalized before this pass runs, so its rule matches
`kashi.silu_and_mul(input, size)` and replaces its result. Its tag still names
`_C.silu_and_mul`. See [Functional Attention](functional-attention.md#rocm-qwen38-ops).
Likewise, the `vllm.mrope` rule matches the two results of the already-functional
`kashi.mrope`: a call returning query and key values instead of overwriting its
arguments. This does not broaden which argument writes are safe to remove;
the importer still rejects cases where another tensor sharing that storage
could observe a changed write.

MRoPE (multimodal rotary position encoding) encodes token locations by rotating
pairs of vector components. A token can represent text or an image/video
location. Attention compares query vectors with key vectors; each vector is
divided into independently used groups called heads. The `positions` tensor
has shape `[3,T]`, with time, height, and width coordinates for `T` tokens.
Each head has `head_size` components, of which the first `rotary_dim` rotate.
The cache has shape `[P,rotary_dim]`: `P` possible positions, each containing
`rotary_dim/2` cosines followed by as many sines. A frequency index selects
one cosine/sine pair, and a section selects which token coordinate supplies
its cache-row index. The three section sizes count these frequency pairs,
assigned either consecutively or interleaved. Query and key share the selected
factors, but may contain different numbers of heads. See the
[`_mrope` implementation](../../python/src/kashi/decompose.py) for the indexing
equations, before/after graph example, and original vLLM source reference.

Ordinary RoPE uses one position axis for every frequency pair. For the
`vllm_ir` form, a one-dimensional positions buffer can exceed the number of
active tokens; only its prefix is used. Batched positions `[B,S]` flatten to
`B*S` tokens for the lookup, then query/key recover their original shapes.
`B` counts independent sequences and `S` counts tokens per sequence. NeoX
pairing joins opposite halves of the rotated prefix, while GPT-J pairing
joins adjacent components; the `vllm_ir` form supports both.

## Non-goals

- `vllm.unified_kv_cache_update` and `vllm.unified_attention_with_output`.
  These stay as custom ops, and so stay as partition boundaries.
- Any IREE pass that reads the tags.
- A general or pluggable decomposition registry. A small dict keyed on operator
  names is enough.
- Legacy `_C.rotary_embedding` variants with `is_neox=False`,
  `rope_dim_offset != 0`, `inverse=True`, or `key=None` raise
  `NotImplementedError`. Partial rotation is supported: the cache width must
  be positive, even, and no greater than `head_size`.

## Anti-goals

- Silent miscompilation. These ops write into their arguments, and the
  decomposition handles that by rerouting later reads to new values (see
  below). If a write would be visible through some other alias, the rewrite
  raises `NotImplementedError` instead of guessing. Examples of such aliases:
  a graph input, or the base or a sibling view of the mutated tensor read after
  the op.
- Decomposing custom calls when the flag is off. Independent importer layout
  safeguards still apply; see the central
  [partitioning specification](../partitioning.md#tensor-layout-and-storage-semantics).

## Approaches considered

1. **Rewrite in FX during `importer._normalize`, and tag via MLIR locations
   (chosen).** `_normalize` already rewrites Dynamo nodes into ATen, so FX's
   helpers handle the rewriting work: node replacement, `meta["val"]`
   through FakeTensor propagation, and use lists. Tagged nodes get a
   `NameLoc` from the existing `_OpaqueContextCache` by overriding
   `get_node_location`.
2. **Rewrite `torch.operator` in MLIR after import.** This would put
   the decomposition next to the partitioner. But it means hand-building
   Torch-dialect ops and their result types in Python bindings, which costs
   more code for the same result.
3. **Retrace with vLLM's `forward_native` implementations.** This reuses
   vLLM's reference math, but needs a second trace of the whole model. That
   changes graph structure beyond the supported calls and couples kashi to
   vLLM layer internals.

Tag carrier: a discardable attribute such as `kashi.decomposed_from` was
rejected. Torch-to-linalg conversion drops attributes on ops it rewrites.
Locations are carried through conversion, and IREE merges them into
`FusedLoc`s on dispatch regions, so a location is the carrier with the best
chance of reaching later passes. This is best effort, and nothing tests that
the tag survives into flow IR.

## Design

### Switch

`compile_iree_fx(gm, *, ..., decompose_custom_ops: bool = False)` passes the
flag to `import_fx(gm, *, decompose_custom_ops=False)`, which passes it to
`_normalize`.

### Rewrite (FX, inside `_normalize`)

When the flag is on, a decomposition step runs over the copied graph *after*
the existing per-node `_normalize_meta`/`_rewrite` loop. By then every input
is an ATen node with `meta["val"]`, and custom-op packets have been resolved
to `.default`. The decomposition emits only ATen `OpOverload`s, each with its
own `meta["val"]`, so no second normalization pass is needed.

For each matching `.default` node:

1. Emit the replacement ATen nodes immediately before it, with `meta["val"]`
   filled in by running each op on the FakeTensor inputs.
2. **Argument writes:** for each mutated argument `m` with new value `m'`,
   replace reads after the custom call with `m'`, leaving earlier reads alone.
   For already-functional calls, replace their result or query/key tuple
   selections directly; those values cannot have reads before their producer.
3. **Alias guard:** reject writes observable through graph inputs or another
   handle to shared storage, including a base or sibling view read after the
   call. Functionalizing a call does not waive these checks.
4. Erase the custom call after its result uses have been redirected. Also erase
   the obsolete tuple-selection nodes for functional rotary calls.

### Normalization and precision

RMS normalization divides each last-axis feature vector by its root-mean-square
magnitude, then optionally multiplies by a learned per-feature weight (gain).
`epsilon` keeps the denominator nonzero for an all-zero vector. Other axes,
such as token and head, identify independent vectors. For `vllm_ir.rms_norm`,
`variance_size` optionally limits the statistics to a prefix of each vector,
but the resulting scale still applies to every feature.

The `vllm_ir` rule computes statistics and inverse-RMS scaling in FP32 (32-bit
float), casts to the weight dtype before the gain multiplication, then restores
the input dtype. BF16 (16-bit bfloat floating point) deliberately rounds away
fraction bits at that first cast. Ordinary `vllm_ir` RoPE similarly casts its
cache factors to each input's dtype **before** multiplication. Keeping only a
final BF16 cast would change both computations. The local FX examples in
[`decompose.py`](../../python/src/kashi/decompose.py) show these rounding points.
Removing a partition boundary must not remove a numeric conversion; shared
layout and conversion rules live in
[partitioning](../partitioning.md#dtype-conversions).

### Indexed rotation

Both ordinary and multimodal rotary rules reinterpret each query/key as
`[tokens, heads, head_size]`. For rotary width `R`, the cache supplies `R/2`
cosine/sine pairs per token. NeoX pairs channel `i` with `i + R/2` in the first
half, reversing that relationship in the second half; GPT-J pairs neighbors.
Each pair `(a,b)` becomes `(a*cos - b*sin, b*cos + a*sin)`, then the result
recovers the original tensor shape. Channels at or beyond `R` are selected
directly from the input, preserving NaNs and signed zeros in the untouched tail.

The indexed form exposes each channel's own factor and partner without
slice/concatenation buffers. Tail indices are clamped before lookup because
`where` evaluates both candidates: selecting the unchanged tail afterward
would not prevent an out-of-bounds read. This representation enables later
fusion but does not guarantee a single kernel. Normalization sinking and
whole-head fusion run on all backends; their ordering and shared partition
contracts are described in [partitioning](../partitioning.md#pipeline-order).

### Tag

Each decomposed call gets an instance id: a counter per op name, in graph
order. Every emitted node gets
`node.meta["kashi_decomposed_from"] = "<op>#<n>"`, for example
`"_C.rms_norm#2"` or `"_C.fused_add_rms_norm#0"`.

`_OpaqueContextCache.get_node_location` is overridden to wrap the base
location. When that key is present it returns
`Location.name("kashi.decomposed:<op>#<n>", childLoc=<original loc or unknown>)`,
so the stack-trace location is kept inside the tag.

`partitioned.mlir` is the file `iree-compile` reads. When the flag is on,
`compile_iree_fx` writes it, and `driver.mlir`, with
`get_asm(enable_debug_info=True)`; otherwise the tags would be stripped before
IREE sees them. With the flag off, both files are still written with plain
`str()`.

Any constants FxImporter makes for a tagged node may or may not get that
node's location. That's fine; only real compute ops need to carry the tag.

## Testing

- Unit tests in `python/tests/test_decompose.py` and
  `python/tests/test_import_fx.py`, CPU only. vLLM schemas load without a GPU.
  For supported calls, build small FX graphs with result buffers or functional
  tuple results, then check:
  - The normalized graph contains no `_C.*` node and runs eagerly to match a
    plain-PyTorch reference implementation.
  - The imported MLIR, printed with debug info, contains
    `kashi.decomposed:_C.<op>#<n>` locations, with distinct ids for two calls
    to the same op.
- Alias guard: a graph that reads the base of a mutated view after the op
  raises `NotImplementedError`.
- Flag off: existing tests pass unchanged.

## Implementation locations

- [`kashi/decompose.py`](../../python/src/kashi/decompose.py) contains the rules;
  [`importer.py`](../../python/src/kashi/importer.py) invokes them after ordinary
  graph normalization.
- The MLIR location spelling is `kashi.decomposed:<op>#<n>`, retaining the
  original location as its child.

Verified while planning: an imported `aten.rms_norm` compiles to flow with
`iree-compile --iree-hal-target-device=cuda`, so no manual fallback is
needed. vLLM's `_C` ops have FakeTensor kernels but no CPU kernels, so the
CPU tests compare against small reference formulas, and only a CUDA-gated
test compares against the real kernels.
