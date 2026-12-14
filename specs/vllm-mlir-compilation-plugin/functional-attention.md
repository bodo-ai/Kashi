# Functional Attention in Imported MLIR

**Status:** Approved
**Builds on:** [vLLM Integration](vllm-integration.md) (lifts its "nothing models the write" non-goal for attention only)

## Intent

`import_fx` emits `torch.vllm.unified_attention_with_output` as a zero-result `torch.operator` that writes into its `output` operand. The operand is a `!torch.vtensor`, so the IR is wrong: as far as value semantics go, the later reads of `output` see the `empty` it was allocated from. The goal is for the imported Torch-dialect MLIR to say what actually happens. Attention produces a new tensor, and later code reads that tensor. Execution must not change: `rebuild_fx` turns the functional form back into the real vLLM op.

## Goals

- In the imported MLIR, every `vllm::unified_attention_with_output` call becomes a call to a functional dummy op, `torch.operator "torch.kashi.unified_attention"`, that returns the attention result. Every later use of the `output` buffer reads that result instead.
- `rebuild_fx` expands the dummy back into a contiguous `empty_like(query)` + `torch.ops.vllm.unified_attention_with_output.default(...)` and uses the buffer as the result. vLLM's real kernel runs, and the end-to-end test still matches uncompiled vLLM.

## Non-goals

- Functionalizing any other mutating op (except [CPU GDN attention](#cpu-gdn-attention) and the [ROCm Qwen3.8 ops](#rocm-qwen38-ops)), including `unified_kv_cache_update` (it already returns its dependency tensor, and its KV-cache side effect is not on a graph value).
- Supporting a non-`None` `output_scale` or `output_block_scale` (quantized output).
- A post-import MLIR rewrite pass.
- A real kernel for the dummy op.

## Anti-goals (failure even if tests pass)

- Dropping, stubbing or reordering the real attention call at runtime.
- Silently rewriting when something else could observe the write: rejecting the rewrite is correct, a wrong IR is not.
- Requiring `kashi` to import vLLM (the importer matches the op by its qualified name).
- Patching vLLM, IREE or PyTorch globally. Defining new ops in kashi's own `kashi` library namespace is allowed.

## Approaches

| Approach | Trade-off | Decision |
| --- | --- | --- |
| **Rewrite during FX normalization (`_normalize`), before IREE imports.** | Follows the existing rewrite pattern on the structural copy. The result type comes from fake-tensor metadata. The resulting MLIR is the same as with B. | **Chosen by the user.** |
| Rewrite the imported MLIR after import. | Operates on the "imported torch-mlir" directly, but needs hand-built result types and ordering-aware use replacement through the Python bindings. No post-import pass exists today. | Rejected. |

## Design

This section is specialized to `vllm::unified_attention_with_output` (vLLM 0.33 schema). The second destination-passing op, [CPU GDN attention](#cpu-gdn-attention), follows the same pattern but differs in its buffer's initial contents, result shape and safety checks, so it has its own rewrite rather than a generic mechanism.

**Dummy op** (`kashi.importer`). `kashi::unified_attention(Tensor query, Tensor key, Tensor value, <opaque> layer_name, Tensor? kv_cache_dummy_dep=None) -> Tensor`, defined when the module loads. Opaque arguments appear as `PyObject` in a schema and cannot be parsed back, so the schema names a kashi-owned opaque type (registered `typ="reference"`); the dispatcher type is still `PyObject`, as in vLLM's op. `output_scale`/`output_block_scale` are omitted because only `None` is supported. The fake impl returns a contiguous `empty_like(query)`; there is no real kernel.

**Importer (`_normalize`).** A call whose `OpOverload` schema name is `vllm::unified_attention_with_output` (matched by name, so `kashi` does not import vLLM):
1. Is rejected (`NotImplementedError` naming the node) when:
   - `output_scale` or `output_block_scale` is not `None`;
   - `output`'s fake value is not contiguous, or differs from `query`'s in shape or dtype (strides of `query` are not compared: in the vLLM graph it is a strided view of a `chunk`);
   - `output` is not fresh: following `aten.view`s back from it must reach `aten.empty` (a graph input, `chunk`/`getitem`, `slice` or any other producer is rejected);
   - any other node computed from the buffer before the call is used after it.
2. Is replaced by `kashi.unified_attention(query, key, value, layer_name, kv_cache_dummy_dep=...)`, with `output`'s fake metadata.
3. Uses of `output` after the call are redirected to the new node; uses before it are unchanged. The now-dead `empty`/`view` are removed by the dead-code elimination that ends `_normalize`, which keeps every non-ATen operator: custom ops such as vLLM's KV-cache update have side effects their schemas do not declare.

**Rebuild (`rebuild_fx`).** `torch.operator "torch.kashi.unified_attention"` (exactly 5 operands and 1 result) becomes `aten.empty_like(query, memory_format=torch.contiguous_format)` followed by `torch.ops.vllm.unified_attention_with_output.default(query, key, value, buffer, layer_name, kv_cache_dummy_dep=dep)`; the MLIR result maps to the buffer. All other `torch.operator`s are unchanged.

**Spec update.** In `vllm-integration.md`, the non-goal "Functionalization, mutation or aliasing semantics of vLLM ops" gets an exception pointing here. The observed-MLIR example stays as the historical probe.

## CPU GDN attention

`vllm::cpu_gdn_attention_core(mixed_qkv, b, a, core_attn_out, layer_name) -> ()` writes `core_attn_out`, which vLLM allocates with `torch.zeros`. Two things differ from `unified_attention_with_output`:

- **The buffer's initial contents are observable.** The kernel returns without writing when there is no attention metadata (profiling) or there are no actual tokens, and it otherwise writes only the scheduled tokens. The rebuilt buffer must therefore be allocated as the input graph did: zeroed, or uninitialized for `vllm::qwen_gdn_attention_core` on CUDA (vLLM 0.35+), where vLLM relies on unwritten rows never reaching sampled outputs.
- **The result shape cannot be derived from the other operands** (`head_v_dim` is not a dimension of any of them), so the functional op takes it as an operand.

**Dummy op.** `kashi::cpu_gdn_attention_core(Tensor mixed_qkv, Tensor b, Tensor a, SymInt[] size, bool zeroed, <opaque> layer_name) -> Tensor`. `zeroed` records whether the buffer came from `zeros` (true) or `empty` (false). The fake impl returns `mixed_qkv.new_zeros(size)` or `mixed_qkv.new_empty(size)` accordingly; there is no real kernel.

**Importer.** The call is rejected (`NotImplementedError` naming the node) when:
- `core_attn_out` is not itself the result of `aten.zeros` or `aten.empty.memory_format` (views, graph inputs and a buffer already written by another call are rejected);
- `core_attn_out` and `mixed_qkv` differ in dtype or device, which the rebuilt buffer takes from `mixed_qkv`;
- `core_attn_out` has any use before the call. Such a use could write to the buffer or create another alias, so no separate alias analysis is needed.

Otherwise the call becomes the dummy, with the allocation's size as `size` and `zeroed` set by its kind. All other uses of the buffer read the result, and the dead allocation is removed.

**Rebuild.** `torch.operator "torch.kashi.cpu_gdn_attention_core"` (exactly 6 operands, a constant bool `zeroed`, and 1 result) becomes `aten.new_zeros(mixed_qkv, size)` (or `aten.new_empty` when `zeroed` is false) followed by `torch.ops.vllm.cpu_gdn_attention_core.default(mixed_qkv, b, a, buffer, layer_name)`; the MLIR result maps to the buffer.

`vllm::qwen_gdn_attention_core` follows the same pattern; see [below](#rocm-qwen38-ops). The other GDN ops (e.g. `vllm::qwen_gdn_attention_core_fused_norm_packed`) are not functionalized.

## ROCm Qwen3.8 ops

**Intent.** On ROCm, Qwen3.8-27B (one GDN layer and one full-attention layer) still imports three mutating ops as zero-result `torch.operator`s. They become functional in the MLIR, and `rebuild_fx` restores the original ops. The goals, anti-goals and constraints above apply.

| vLLM op | Writes | Functional op |
| --- | --- | --- |
| `vllm::qwen_gdn_attention_core` | `core_attn_out`, from `zeros` (or `empty` on CUDA) | `kashi::qwen_gdn_attention_core(mixed_qkv, b, a, size, zeroed, layer_name) -> Tensor` |
| `_C::silu_and_mul` | its first argument, from `empty` | `kashi::silu_and_mul(input, size) -> Tensor` |
| `vllm::mrope` | its inputs `query` and `key` | `kashi::mrope(<same arguments>) -> (Tensor, Tensor)` |
| Triton launch (`triton_kernel_wrapper_mutation`, e.g. vLLM's fused QK norm, RoPE and gate) | the tensors its kernel stores to, from `empty` | `kashi::triton_launch_functional(tensors, integers, sizes, template, allocations, written) -> Tensor[]` |

### Approaches

| `mrope` restoration | Trade-off | Decision |
| --- | --- | --- |
| **In place on the operands, with checks in `rebuild_fx`.** | Restores the original call without copies. MLIR that still reads an old value cannot be rebuilt. | **Chosen by the user.** |
| Clone `query` and `key` first. | Correct for any valid MLIR, but copies both tensors in every full-attention layer. | Rejected. |

| `silu_and_mul` decomposition | Trade-off | Decision |
| --- | --- | --- |
| **Functionalize first; the decomposition matches `kashi::silu_and_mul`.** | One order for all graphs; the rule no longer handles a mutated buffer. | **Chosen by the user.** |
| Decompose first; functionalize what is left. | Leaves the decomposition unchanged, but makes functionalization depend on the flag. | Rejected. |

### Design

**GDN.** Same checks and rebuild as CPU GDN. vLLM's schema also marks `a_or_z_out` as written, but that only happens with `use_aiter=True`, which is an [exception](#exceptions). With `use_aiter=False` it is the read-only `a`.

**`silu_and_mul`.** The kernel writes the whole buffer, so its initial contents do not matter. The call is rejected unless the buffer is itself the result of `aten.empty` or `aten.new_empty`, has the dtype and device of `input`, and has no use before the call. `size` is the allocation's size. Arguments are bound by position, because the buffer's name differs between vLLM builds. Rebuild emits `aten.new_empty(input, size)` and `_C.silu_and_mul(buffer, input)`; the buffer is the result.

**`mrope` import.** Uses of `query` and `key` after the call read the corresponding result; earlier uses are unchanged. The call is rejected when:
- `query` or `key` is a graph input, or a view of one;
- either shares storage with another operand, including each other (except for different pieces of one split; see [Exceptions](#exceptions));
- another alias of either is read after the call.

**`mrope` rebuild.** Restoring the write makes the old value and the result the same FX node, so stale reads must be found first. `rebuild_fx` therefore builds the functional call and its two results, then, once the graph is complete and in graph order, for each call:
1. applies the import checks above, where *any* later read of the old `query` or `key` (not only of another alias) is an error;
2. emits `vllm.mrope` in its place, and replaces the two results with `query` and `key`.

Graph order matters for chained calls: after the first is restored, its results are the second call's operands, so a late read of them is found by the second check. The checks raise `NotImplementedError` and never fall back to a copy.

**Triton launches.** `written` lists the indices among the launch's tensors that the kernel writes, from PyTorch's analysis of the kernel's TTIR (`get_mutated_tensors`). Where that fails (e.g. under the Triton interpreter), PyTorch counts every tensor as written. A tensor passed to several kernel arguments is one tensor.

A written tensor that exists only for the launch is not an operand: the functional op allocates it, and later uses read its result. It must be a contiguous `empty`, `zeros`, `new_empty`, `new_zeros`, `empty_like` or `zeros_like` whose size is a list of values, and nothing may use it before the launch except other such buffers made like it (vLLM's `gate_out = empty_like(q_out)`). An `*_like` buffer takes its size from its source's allocation if there is one, and otherwise from `sym_size` of its source, read when the graph runs. `sizes` (flattened) and `allocations` (JSON: index among the launch's tensors, rank, dtype, device, whether zeros) describe the buffers. Since unwritten parts of `empty` are undefined either way, a new buffer is equivalent even if the kernel writes only part of it; `zeros` stays `zeros`.

Other written tensors are operands, handled like `mrope`: the same import checks, and the rebuild restores `kashi::triton_launch` in graph order after the checks. The rebuild allocates the buffers (`aten.empty.memory_format` or `aten.zeros`) just before the launch, at their positions among its tensors. The results become the buffers and written operands, without copies. The functional op has an eager implementation that launches on new buffers and copies, but `rebuild_fx` never emits it.

**Aliases.** Import, rebuild and decomposition share one analysis. Decomposition follows only the views that schemas declare, plus `_unsafe_view`. The in-place checks also follow aliases that schemas do not declare. Every composite ATen op can be one (e.g. `type_as`, or `dropout` when not training), except a few known to return new storage (e.g. `linear`), and so can `unsafe_split` and `unsafe_split_with_sizes`. The results of in-place ATen ops are followed too. This rejects some safe graphs. Custom ops are trusted to declare their aliases.

**Decomposition.** `_normalize` functionalizes before decomposing. The `silu_and_mul` rule matches `kashi::silu_and_mul` instead of `_C::silu_and_mul` and replaces its result. Locations still name the original call (`_C.silu_and_mul#<n>`). The other rules are unchanged.

**IREE path.** It shares the importer, so it gets the new ops. They are `torch.operator`s, so they stay in the PyTorch driver like the ops they replace, and the driver is rebuilt by `rebuild_fx`.

### Testing

- **Import:** each op is imported in functional form, with static and dynamic shapes where a size is involved; later reads use the results; each reject case raises. The [exceptions](#exceptions) import as zero-result ops and rebuild as the same calls; similar calls outside them are still rejected.
- **Rebuild:** each op expands to the original call with the right binding. For `mrope`, no copy is made and results are the operands; a late read of an old value (directly or through a view), a graph-input operand, operands sharing storage, and a late read in a chain of calls are all rejected.
- **Decomposition:** existing tests run through normalization; numerics and tags are unchanged, and the MLIR has no `torch.operator`.
- **ROCm:** a rebuilt graph matches vLLM's real `mrope` and `silu_and_mul` kernels, and `~/qwen_27_test.py` runs. Its MLIR has no zero-result `torch.operator`, and its token ids match the run before this change.

### Builder's calls (not decided with the user)

- Requiring a directly allocated buffer for `silu_and_mul`.
- Limiting the `mrope` exception to different pieces of the same split or chunk. Other operands that share storage are rejected, even if they do not overlap.
- Keeping `_C.silu_and_mul` in decomposition tags.
- Functionalizing Triton launches like `mrope`, and keeping those that write a graph input unchanged (see [Exceptions](#exceptions)).
- Allocating a Triton launch's buffers in the functional op, rather than passing them as operands (decided by the user), limited to the allocations and uses above.

### Exceptions

**Decided by the user.** These calls stay zero-result `torch.operator`s, as before this change, and are rebuilt as the same calls. They run as before, but the MLIR does not model their writes, so a pass that reorders, merges or removes operations based on value semantics can break them:

- `mrope` whose `query` and `key` are, or are views of, different pieces of the same split or chunk (e.g. vLLM's Qwen2 attention on ROCm with 2-D positions). Functionalizing it needs proof that the pieces do not overlap.
- Triton launches that write a graph input, or a tensor that may share storage with one, and launches that write nothing. Functionalizing a write to a graph input needs a copy back into it.
- `qwen_gdn_attention_core` with `use_aiter=True`, which vLLM uses when AITER's Triton GDN kernels are available and fused GDN speculative decoding is off. Functionalizing it needs two results, and knowing what the kernel leaves unwritten.

### Known regressions

Before this change, these cases imported and rebuilt with the write not modeled in the MLIR. They now raise `NotImplementedError`:

- `silu_and_mul` into a buffer from `empty_like` or `zeros`, or into a view, with or without decomposition.
- `mrope` whose `query` or `key` is a dtype conversion of a graph input, even when the conversion copies.

## Testing

- **Importer** (`test_import_fx.py`): graphs calling the real vLLM ops are captured with Dynamo without running them (real attention needs vLLM's forward context).
  - The output buffer's later uses read the dummy's result, no `unified_attention_with_output` remains, and the module verifies.
  - Chained layers, and `output` passed as `kv_cache_dummy_dep`, import correctly.
  - Each reject case raises.
- **Rebuild** (`test_mlir_to_fx.py`, hand-written MLIR): the dummy expands to `empty_like` + the vLLM op, once, with the right binding; the result is the buffer; a dummy without a result is rejected.
- **CPU GDN attention** (`test_import_fx.py`, `test_mlir_to_fx.py`): import with static and dynamic shapes, chained and unused calls, and each reject case; the dummy expands to `new_zeros` + the vLLM op; running the rebuilt graph without attention metadata returns zeros.
- **End-to-end** (`test_vllm_integration.py`): the imported MLIR contains `torch.kashi.unified_attention` and no `unified_attention_with_output`; execution still matches uncompiled vLLM.

## Left to the builder

- Helper names and diagnostic wording.
