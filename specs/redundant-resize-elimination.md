# Redundant resize elimination

**Status:** Approved

## Intent

Remove redundant shape operations from imported Torch dialect MLIR using a C++ pass in Kashi’s native compiler. “Resize” means reshape, view, and slice here, not interpolation or in-place `resize_`. Preserve tensor values, shape, dtype, and observable layout and aliasing without adding runtime guards. Adding fusion patterns is out of scope.

## Prior art

[vLLM’s `NoOpEliminationPass`](https://github.com/vllm-project/vllm/blob/main/vllm/compilation/passes/utility/noop_elimination.py) collapses `aten.reshape`/`aten.view` chains, removes same-shape reshapes/views and slices, and replaces a `slice_scatter` with its update when the base and update shapes match. It uses `statically_known_true` for dimension equality, including symbolic dimensions. The pass helps expose RMSNorm–quantization fusion; it explicitly limits chain bypasses and disables scatter replacement when the graph may mutate.

## Approaches

- **Recommended: a native Torch dialect pass.** Run while Torch reshape, view, and slice are still recognizable, before IREE lowers the Torch input. Use only facts encoded in MLIR; leave Python import unchanged.

## Rewrite contract

Register the C++ pass with Kashi’s native IREE integration and run it on imported Torch IR before Torch input lowering, using the existing native pipeline in `cpp/lib/iree_compiler.cpp`. Restrict rewrites to value-semantic tensors; do not rewrite mutable Torch tensors or paths where storage identity or layout remains observable. Replacing a result must preserve its MLIR type. Prove dimensions and bounds from static type facts, constants, or matching dimension SSA values; equal unknown extents (`?`) are not evidence of equality. Leave unsupported or unprovable cases unchanged.

- **Identity reshape/view:** forward the input only when equal rank and pairwise equal dimensions are proven and the operation’s layout preconditions are known to hold. A matching result type alone is not proof.
- **Reshape/view chain:** bypass an intermediate only when the direct operation is proven valid and produces the same logical element order and any observable layout; do not assume contiguity from a Torch tensor type. Preserve the final shape operand and retain intermediates with other users. Leave chains with unproven layout or view legality unchanged.
- **Identity slice:** forward the input only for a provably full-range, unit-step slice with unchanged shape and layout. Match static endpoints and symbolic bounds only when the proof needs no new guard. Do not infer a full-range slice from equal extents alone.
- **`slice_scatter`:** leave unchanged in this pass. It produces a fresh result, and equal shapes do not prove that substituting the update is alias-safe.

## Acceptance

Native MLIR tests should show removal of a proven identity reshape/view, collapse of a provably legal reshape chain with a live side user, and removal of a full-range unit-step slice. Include a dynamic case whose equality is proven by SSA and a negative case with equal-looking unknown extents but no proof. Also retain partial or non-unit-step slices, mutable tensors, chains with unproven view legality, and `slice_scatter`. Check the rewritten IR and run a focused CPU compiler integration test that confirms the native pipeline applies the pass and preserves output values.
