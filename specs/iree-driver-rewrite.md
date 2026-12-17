# Apply IREE partition decisions to the original FX graph

Status: proposed. Scope: `compile_iree_fx` and its `torch.compile` wrapper.

## Decision

Keep partitioning in MLIR. Keep the MLIR driver as a compiler artifact, but use it only to derive a plan for replacing regions of the original FX graph. Do not translate the driver's PyTorch operations back into FX.

Today `compile_iree_fx` calls `rebuild_fx` even when there are no compiled functions. For a mixed graph, that makes reassembly responsible for recovering PyTorch semantics that the importer deliberately simplified. Instead, the source FX graph should supply every operation that still runs in PyTorch, including its arguments, mutations and output structure. The compiler should supply only the boundaries and calling convention of compiled work.

This does not move support decisions into Python, change IREE code generation or introduce a new runtime. Flow dispatch reconstruction inside a segment remains necessary. The separate eager `compile_fx` round trip belongs in test utilities, including its MLIR translator. It must not handle compiled segments. See the [IREE backend](../python/src/kashi/iree_backend.py).

## Example: attention with an output buffer

Before partitioning:

```text
q = project(x)
buf = empty(...)
attention_with_output(q, buf)
y = normalize(buf)
return (y, buf)
```

After applying the plan:

```text
q = segment_0(x)
buf = empty(...)
attention_with_output(q, buf)
y = segment_1(buf)
return (y, buf)
```

Here the segment names stand for the FX nodes emitted by the existing handlers. The importer may represent the attention write as an SSA result. That result denotes `buf` **after** the write, not the return value of the FX attention call. The second segment must run after attention even though `buf` was allocated earlier. The allocation, write and returned buffer retain their original relationship.

## Internal contract

The plan is local to one compilation. It is not a public API or a new on-disk format. Derive it from the partitioned driver and outlined functions before lowering erases source information.

| Record | Required information |
| --- | --- |
| Source operation | Compilation-local ID assigned before import, mapped to the original FX node. Track all operations produced by decomposition and any compiler-only helpers. |
| Source value | Producer ID and result path, or a graph input or attribute. For an observable write, identify the affected storage and the write that must precede the read. |
| Segment invocation | Unique call ID, function symbol, covered source IDs, ordered operand bindings, ordered result bindings and legal insertion point in source order. |
| Retained operation | Reference to the source node, with ordering constraints for reads and writes. No copy of its operator schema or Python arguments. |

Distinguish a call from its callee: two calls to one function have separate results. Bind by position, not by shape, printed SSA name or debug location. A result may serve several consumers or appear repeatedly in the graph output. Account for unused result slots without shifting later bindings. Constants may be bound directly when their type and value are known.

The importer owns the source map. Propagate IDs through normalization, decomposition and outlining; record membership while outlining rather than inferring it from optimized kernels. Python resolves IDs against the exact graph that was imported. Do not annotate or mutate the caller's graph. Driver returns provide a consistency check on value bindings; the original FX output node determines Python nesting.

## Planning and validation

1. Resolve each driver call to its handler and source region. Classify every other live driver value as a source value, a segment result or a supported literal. Compiler-only helpers must be internal to a segment or resolve to an existing binding. Never synthesize arbitrary Torch operations from the driver.
2. Require a complete replacement for every removed FX node. If import expands one node into several operations, keep them together at the partition boundary. Internal intermediate values cannot cross that boundary unless they have an explicit source binding. When a split would violate this rule, keep the entire source operation in FX and recompute affected boundaries before code generation.
3. Check that every external use, including graph outputs, has a replacement. Match operand and result arity, types and ordering against the segment ABI. Preserve existing result handling for views and aliases; a fresh tensor cannot substitute for observable shared storage.
4. Schedule each invocation after all inputs and required writes and before its first dependent use or conflicting write. Preserve retained nodes' relative order. Use alias analysis for reads through views and shared inputs. If a noncontiguous region has no legal insertion point, split it or retain it in FX during partitioning. Do not move work across an unknown effect.
5. Reject inconsistent plans before rewriting. Report the call, source ID and violated constraint where available. Missing provenance, handlers or bindings are compiler errors, not reasons to silently run eager or retry with `rebuild_fx`.

## Applying the plan

Work on a graph copy that preserves module attributes and parameter identity. Maintain a source-value-to-current-FX-value map. At each validated insertion point, pass resolved operands to the existing segment handler and bind its ordered results. Redirect external uses only, including nested output references. Erase covered nodes in reverse dependency order once all uses are accounted for. Do not use blanket dead-code elimination to remove calls with no tensor users.

Keep retained targets, positional and keyword arguments, metadata and output containers intact except for replaced value references. Preserve kernel metadata annotation and artifact lifetime. Run FX lint and recompile before returning `IreeCompilation`. With zero segments, return an equivalent graph with no handler calls and the existing no-artifact result. With full coverage, retain the original input and output interface even if no PyTorch compute nodes remain.

## Delivery and acceptance

Use one production FX assembly path, including the empty plan for zero segments. Do not ship the reverse translator in `kashi`. The change should reduce total production source lines under `python/src/kashi` relative to the base branch; count files moved to tests separately from code deleted outright.

Use the original eager graph as the behavioral oracle. Compare values, structure, observable writes and storage relationships, not just generated graph text.

| Case | Required observation |
| --- | --- |
| No segments; fully compiled graph | Same calling convention and nested outputs; original graph remains callable and unchanged. |
| Compiled regions around a custom call | Original target and kwargs survive; the call executes exactly once in the correct order. |
| Attention output buffer; in-place write observed through a view | Later reads see the write; caller-visible storage identity is preserved. |
| Multiple results, unused slots, repeated outputs and repeated callee | Each consumer sees the correct invocation and result slot. |
| Decomposition crossing a proposed boundary; conflicting effects | Partitioning keeps the operation whole or splits the region legally; no duplicated computation or reordered write. |
| Missing source ID, unresolved operand or mismatched ABI | Compilation fails with a specific diagnostic and leaves the input graph untouched. |

Exercise affected CPU backend and partitioner tests, then verify target-specific dispatch and stream behavior on supported GPU hardware. CPU results do not establish GPU correctness.

The key review question is whether each segment boundary can be expressed in original FX values without losing mutation ordering. If that requires a general interpreter for residual MLIR operations, the proposed simplification has not been achieved.
