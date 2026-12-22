# Remove the separate IREE partition driver

Status: proposed against `main`.

## Decision

Outline compiled regions in place in the imported Torch MLIR module. Keep the original `@main` as the entry point for FX reconstruction. Write one `partitioned.mlir` containing `@main` and the outlined function definitions. Remove the separate driver module, its private declarations and `driver.mlir`.

This removes the duplicate program construction, not the need to represent execution order. The residual program is still MLIR. Python still calls `rebuild_fx` with `imported.out_spec` and the existing segment handlers. Do not introduce FX node IDs, provenance tracking, a replacement planner or edits to the source FX graph. Keep importer normalization, decomposition, partition policy and standalone MLIR-to-FX conversion unchanged.

## Example

For `a = relu(x); b = custom(a); c = add(b, a); return (c, a, c)`, the partition snapshot contains the following structure (types omitted):

```mlir
func.func @main(%x) {
  %a = func.call @segment_0(%x)
  %b = torch.operator "custom"(%a)
  %c = func.call @segment_1(%b, %a)
  return %c, %a, %c
}
func.func @segment_0(%x) {
  %a = torch.aten.relu %x
  return %a
}
func.func @segment_1(%b, %a) {
  %c = torch.aten.add.Tensor %b, %a
  return %c
}
```

The retained call stays where it was. SSA uses carry the direct dependency between segments and both references to `%c`. Function definition order does not schedule execution.

## Native partitioning

Keep classification, alias and mutation boundaries, source-device selection, constant closure and `computeSegmentABI` in the [partitioner](../cpp/lib/iree_partition.cpp). Compute the ordered inputs and outputs before changing the operations they reference.

Outline each nonempty run into a definition in the same module. Replace the run at its original position with a `func.call` to that definition. Rewrite external uses of each live result to the corresponding call result, including later segment inputs and the original return. Process runs from last to first so earlier replacements update already inserted calls rather than invalidating saved operands. Preserve shared constants needed by retained operations and clone constants needed inside outlined bodies. Erase replaced operations only after their live uses have been redirected.

Verify the combined module while calls and definitions are both present. Remove `Partition::driver` and the separate `buildDriver` traversal. Do not clone retained operations into a new entry point or emit duplicate declarations.

## Snapshot and lowering

The [compiler](../cpp/lib/iree_compiler.cpp) writes the verified combined module to `partitioned.mlir` before erasing `@main` from the in-memory module. Only outlined definitions enter IREE lowering. Preserve existing export names, segment signatures, VMFB generation and dispatch. This replaces the two-file checkpoint contract in [Embedded IREE compiler](embedded-iree-compiler.md).

With no segments the snapshot contains only `@main`. Skip lowering and linking, and reconstruct the graph with an empty handler map. Apply the same snapshot contract to ordinary MLIR inputs without requiring FX metadata.

## Python reconstruction

Parse `partitioned.mlir` with `iree.compiler.ir.Module.parse` in an MLIR context. Discover `func.func` operations by operation name and read `sym_name` attributes. Resolve `func.call` targets through MLIR symbol references and follow SSA operands and results directly. Do not use regular expressions, printed operation text or line order to recover program structure.

Parse the snapshot once in the [backend](../python/src/kashi/iree_backend.py). Exclude `@main` from [segment discovery](../python/src/kashi/iree_reassembly.py). Build handlers from the outlined definitions as today. Pass the same module to [rebuild_fx](../python/src/kashi/mlir_to_fx.py) on both the compiled and zero-segment paths.

In segment-handler mode, allow segment definitions alongside exactly one single-block `@main`. Traverse only the entry block. Reject unexpected symbols and calls without handlers. Keep the standalone converter's strict single-function contract. Preserve existing reconstruction of retained operations, output nesting, aliasing and writes. Do not read a stale `driver.mlir` or require a second parse.

## Acceptance

- Native partition tests verify calls against definitions, including multiple same-typed results, shared constants, repeated returns and a direct dependency across a retained operation.
- Checkpoint tests verify that a fresh compilation writes no `driver.mlir`, that the snapshot contains exactly one `@main`, and that lowering sees only segment definitions.
- CPU backend tests compare fully retained, fully compiled and mixed graphs with eager execution. Check that retained effects run once, writes through views remain visible and nested outputs preserve repeated values.
- Reconstruction tests cover missing handlers, unexpected functions and zero segments. Run existing standalone round-trip tests unchanged.
- Update artifact consumers and documentation that assume two files or count every function as a compiled segment. No test should need a synthetic driver module to inspect partition results.
