# Redundant resize elimination

**Status:** Approved

## Intent

Remove redundant shape operations from imported Torch dialect MLIR using a C++ pass in Kashi’s native compiler. “Resize” means reshape, view, and slice here, not interpolation or in-place `resize_`. Preserve tensor values, shape, dtype, and observable layout and aliasing without adding runtime guards. Adding fusion patterns is out of scope.

## Prior art

[vLLM’s `NoOpEliminationPass`](https://github.com/vllm-project/vllm/blob/main/vllm/compilation/passes/utility/noop_elimination.py) collapses `aten.reshape`/`aten.view` chains, removes same-shape reshapes/views and slices, and replaces a `slice_scatter` with its update when the base and update shapes match. It uses `statically_known_true` for dimension equality, including symbolic dimensions. The pass helps expose RMSNorm–quantization fusion; it explicitly limits chain bypasses and disables scatter replacement when the graph may mutate.

## Approaches

- **Native Torch dialect pass.** Run while Torch reshape, view, and slice are still recognizable, before IREE lowers the Torch input. Import guaranteed symbolic shape relationships as `torch.bind_symbolic_shape` operations, not as reshape-specific rewrite tags.

## Rewrite contract

Register the C++ pass with Kashi’s native IREE integration and run it on imported Torch IR before Torch input lowering, using the existing native pipeline in `cpp/lib/iree_compiler.cpp`. Restrict rewrites to value-semantic tensors; do not rewrite mutable Torch tensors or paths where storage identity or layout remains observable. Replacing a result must preserve its MLIR type. Prove dimensions and bounds from static type facts, constants, or matching dimension SSA values; equal unknown extents (`?`) are not evidence of equality. Leave unsupported or unprovable cases unchanged.

- **Identity reshape/view:** forward the input only when equal rank and pairwise equal dimensions are proven and the operation’s layout preconditions are known to hold. A matching result type alone is not proof.
- **Reshape/view chain:** bypass an intermediate only when the direct operation is proven valid and produces the same logical element order and any observable layout; do not assume contiguity from a Torch tensor type. Preserve the final shape operand and retain intermediates with other users. Leave chains with unproven layout or view legality unchanged.
- **Identity slice:** forward the input only for a provably full-range, unit-step slice with unchanged shape and layout. Match static endpoints and symbolic bounds only when the proof needs no new guard. Do not infer a full-range slice from equal extents alone.
- **`slice_scatter`:** leave unchanged in this pass. It produces a fresh result, and equal shapes do not prove that substituting the update is alias-safe.

### Symbolic reshape/view chains

Bind a tensor axis to a symbolic SSA value or shape expression only when the relationship follows from the graph or from an entry-point guard that is enforced. Raw FX and guard-dropping entry points cannot use guard-derived facts. Never infer equality from matching `?` extents, matching example sizes, or the mere presence of symbolic FX metadata.

The importer binds a dynamic leading axis shared by a tensor and its contiguous clone in a graph with only read-only ATen calls. The remaining axes must be positive constants in the source tensor’s executable allocation or reshape operand; static sizes seen only in FX metadata do not qualify. It does not treat independently supplied symbolic integers as tensor sizes, even if their FX metadata uses the same symbol.

Use the bindings to establish element-count equality and exact inference for a single `-1`. Preserve error behavior: if an intermediate can fail for an admitted input, do not bypass it. Do not assume that dynamic dimensions are nonzero or relax the layout and aliasing checks. Preserve the final shape operand and intermediates with other users. Remove the shape bindings before partitioning; they are not runtime operations or guards.

## Acceptance

Native MLIR tests should show removal of a proven identity reshape/view, collapse of a provably legal reshape chain with a live side user, and removal of a full-range unit-step slice. Include a dynamic case whose equality is proven by SSA and a negative case with equal-looking unknown extents but no proof. Also retain partial or non-unit-step slices, mutable tensors, chains with unproven view legality, and `slice_scatter`. Check the rewritten IR and run a focused CPU compiler integration test that confirms the native pipeline applies the pass and preserves output values.

For symbolic chains, cover a guaranteed equality that collapses the chain, the same chain without that guarantee, and a mismatched extent whose error must not be suppressed. Also cover ambiguous or non-exact inference and a live intermediate. Check that no shape bindings reach partitioning and that CPU execution agrees with eager execution across multiple dynamic sizes.
