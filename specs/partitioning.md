# Partitioning Torch graphs

This is the reference for how Kashi divides imported Torch IR into compiled functions and a Python driver. The implementation is [`cpp/lib/iree_partition.cpp`](../cpp/lib/iree_partition.cpp); the public native interface is [`partitionTorchModule`](../cpp/include/kashi/iree_partition.h).

## Terms and scope

- A **segment** is a run of operations outlined into a `segment_N` function and passed to IREE for compilation.
- The **driver** is the surrounding graph. Its MLIR representation contains segment calls and the operations retained for execution by PyTorch; Python reconstructs an executable FX graph from it.
- A **boundary** is an operation retained in the driver. It ends the preceding run and separates it from the following run; the boundary operation itself is not part of either compiled segment.
- **Aliases** are tensor handles that can refer to the same object or share element storage. Writes through one handle may be visible through another, even when their shapes differ.
- **Value semantics** means an operation can be understood from its input and output values without depending on tensor identity or observable shared storage. Torch-MLIR records this property with the `HasValueSemantics` operation trait.
- **Outlining** means replacing a run with a call to a separately defined function. Its calling convention, or **ABI**, specifies the values crossing that function boundary.

A segment is not a GPU kernel. IREE subsequently decides how many kernel dispatches implement a segment and which operations fuse. Removing a Kashi boundary makes joint optimization possible; it does not guarantee one dispatch. Conversely, IREE cannot fuse operations across separate segment calls in the driver. The partitioning rules below are not specific to AMD or NVIDIA.

## Pipeline order

1. **Normalize and import FX.** [`importer.py`](../python/src/kashi/importer.py) copies the FX graph, normalizes operators and metadata, and optionally decomposes supported custom operations. Precision promotion, when requested by the IREE backend, runs after decomposition. The importer then rewrites known noncontiguous dtype changes before Torch IR loses the original stride information. `_LayoutNodeImporter` attaches layout evidence to supported views during import.
2. **Simplify imported Torch IR before partitioning.** [`prePartitionOptimizations`](../cpp/lib/iree_compiler.cpp) runs the following passes in order before `partitionTorchModule` and before IREE's lowering pipeline:
   - `kashi-fold-inverse-views`: removes proven flatten/unflatten round trips and resolves size queries on their intermediate views; see [inverse views](#flattenunflatten-round-trip-removal).
   - `kashi-eliminate-redundant-resize`: removes proven redundant reshape/view/slice operations and collapses supported resize chains. Its implementation and local IR examples are in [`redundant_resize.cpp`](../cpp/plugin/redundant_resize.cpp).
   - `kashi-fold-identity-dtype-casts`: removes conversions proven to return their input unchanged; see [identity casts](#identity-cast-removal).
   - `kashi-sink-rotary-normalization`: moves a normalization chain next to its position-dependent channel-pair rotation, across unrelated lookup preparation, when alias and user-order checks permit. Size queries use the raw head's shape when a last-axis, keepdim reduction and channel-only gain prove normalization preserves it. Shape queries remain in the driver without requiring a normalized tensor before lookup preparation. Actual data readers, mutations, and strided conversions keep their existing safeguards. The arithmetic and rounding are unchanged. The implementation and before/after IR are in [`sink_rotary_normalization.cpp`](../cpp/plugin/sink_rotary_normalization.cpp).
   - `kashi-localize-index-generators` then clones proven constant-only integer/bool generator recipes into their consuming runs. This avoids transporting shared index or mask tensors across segment calls while preserving observed values and the original arithmetic. Runtime dependencies, unknown extents, random operations, and mutation/identity observations prevent localization. The implementation is [`localize_index_generators.cpp`](../cpp/plugin/localize_index_generators.cpp).
3. **Classify and outline.** The native partitioner produces `partitioned.mlir` with segment definitions and `driver.mlir` with their calls and retained operations.
4. **Lower segments and rebuild execution.** IREE lowers only the segment module. After its GlobalOptimization phase and before it creates dispatches (separately scheduled kernel calls), Kashi runs `kashi-fuse-whole-head-rope` followed by `kashi-fuse-sibling-epilogue` on every backend. Whole-head fusion rewrites matched normalization and channel-pair rotation inside a segment to share per-vector reduction results; it does not merge Kashi segments. Its tensor dimensions, rounding requirements, and before/after IR are documented in [`fuse_whole_head_rope.cpp`](../cpp/plugin/fuse_whole_head_rope.cpp). Sibling epilogue fusion merges compatible elementwise siblings into the tail of a reduction or matmul's consumer chain, as described in [`fuse_sibling_epilogue.cpp`](../cpp/plugin/fuse_sibling_epilogue.cpp). `kashi-fuse-sibling-pointwise` runs afterward on every backend. It inlines cheap coordinate recipes and merges two single-output pointwise operations only when they have the same proven iteration domain and are the only consumers of an identically indexed pointwise intermediate. This gives IREE a chance to eliminate the intermediate. If each result feeds a separate reduction or contraction, Kashi leaves the pair available for independent fusion instead. Its implementation is [`fuse_sibling_pointwise.cpp`](../cpp/plugin/fuse_sibling_pointwise.cpp). IREE still decides which operations share a dispatch. [`iree_backend.py`](../python/src/kashi/iree_backend.py) and [`iree_reassembly.py`](../python/src/kashi/iree_reassembly.py) splice the resulting dispatches into the reconstructed FX driver. The importer's saved output tree description restores the original nested Python result structure.

## Partitioning algorithm

The native entry point accepts one module containing only a single-block `func.func @main` ending in `func.return`. Operations inside that block, other than the return, must be Torch operations without nested regions. Unsupported structure is a compilation rejection, not a request for another segment.

`classifySourceOps` and the subsequent construction helpers proceed as follows:

1. Walk the source block in order. Record tentative boundaries using the [boundary rules](#boundary-rules), and record constants separately. Recognize `torch.constant.*`, Torch value-tensor literals, and non-boundary `torch.prim.ListConstruct` operations whose operands are all already recorded constants. Constants with operands are rejected, except for these constant lists. Record and check source-device literals during this walk.
2. Reconsider tentative boundaries for [internal dense views](#internal-dense-views). Walk backward so consumers are classified before their producers. This can remove a view boundary but does not erase the view operation.
3. Walk forward again to form runs. Each retained boundary starts a new run; constants belong to the separate constant pool rather than to a run. Only now assign nonconstant operations to segments, so removed view boundaries do not leave obsolete cuts.
4. Determine each nonempty run's [inputs, outputs, and required constants](#segment-inputs-outputs-and-constants). Outline it into the segment module and add a matching private declaration to the driver module.
5. Rebuild `@main`, replacing runs with calls and cloning constants and retained boundary operations in source order. Map call results back to the original values and clone the original return with that mapping. Verify the resulting driver module.

Empty runs are not outlined, but their indices are preserved when naming segments. Consecutive boundaries can therefore produce gaps in the `segment_N` numbering; the largest suffix is not the segment count.

## Boundary rules

### Explicit driver operations

[`isExplicitBoundary`](../cpp/lib/iree_boundary.h), shared by partitioning and index-generator localization, recognizes these operation names and overload families:

| Operation | Why it remains in the driver |
|---|---|
| `aten.size`, `aten.sym_size` | Preserve runtime shape queries outside compiled arithmetic. Their integer results may feed later segments. |
| `aten._unsafe_view`, `aten.unsafe_split`, `aten.unsafe_split_with_sizes` | Preserve storage-sharing view/split behavior; these do not receive the internal dense-view exception. |
| `aten.clone` | Preserve explicit copying and storage identity. |
| `aten.cat` | Tensor lists are constructed in the driver, while the supported Torch-MLIR lowering requires an in-segment list construction rather than a list argument. |
| `aten._to_copy` | Preserve conversions/copies that can consume noncontiguous storage or change devices; see [dtype conversions](#dtype-conversions). |
| `aten.zeros`, `aten.empty`, `aten.empty_*`, `aten.new_empty`, `aten.new_empty_*` | Preserve allocated storage for later driver mutations. In particular, a custom operation may write only part of an output, so its zero initialization and later writes must refer to the same buffer. |

These are specific name checks, not a rule that every shape operation, copy-like operation, or allocation-looking operation is automatically recognized. Schema and trait checks apply in addition.

Opaque custom calls represented by `torch.operator` also remain in the driver, including calls whose implementations Kashi does not compile. Their placement and argument/result wiring are preserved. For example, an operation that updates a persistent model buffer must observe the original buffer, not a newly materialized tensor containing only the same initial values.

### Schema and operation-trait checks

For `torch.aten.*`, production Python bindings supply [`schemaBoundary`](../cpp/bindings/module.cpp), which consults PyTorch's operator schema. A schema describes an operator's argument/result types and possible storage aliasing or writes. Any alias annotation on a result or argument makes the operation a tentative boundary. Argument annotations are included conservatively because nested container alias annotations are not fully exposed by the Python schema API.

The native partitioner caches the query result by operation name. If a supplied schema query cannot find an ATen schema, compilation fails even if the operation also matches an explicit boundary name. Without a schema callback, native callers instead require a registered ATen operation and use its `HasValueSemantics` trait. A missing schema is not silently treated as a pure operation.

A proven [numeric dtype change](#numeric-dtype-changes) bypasses the schema/trait aliasing boundary, but not the explicit boundary rules. Selected [dense views](#internal-dense-views) are reconsidered afterward.

For other Torch operations that are not already boundaries, constants, value-tensor literals, or list construct/unpack operations, the partitioner requires a registered operation and keeps it in the driver unless it has `HasValueSemantics`. This is not a general fallback for arbitrary unknown operations: unregistered operations outside the recognized cases are rejected.

### Lists and runtime shapes

`isDriverList` distinguishes containers that the driver must assemble from compile-time constants:

- A `torch.prim.ListConstruct` stays in the driver if its element type contains tensors, including tensors inside nested lists.
- A list construction whose element type contains integers stays in the driver unless every operand is already in the constant pool. Thus a shape assembled from runtime size queries causes a boundary; a shape built entirely from integer constants does not.
- A `torch.prim.ListUnpack` stays in the driver if its element type contains tensors or its list operand is not a recorded constant.
- Other list constructions are still subject to the normal classification and later lowering constraints; these rules do not promise arbitrary container support.

Dynamic tensor extents are not inherently boundaries. A constant view shape such as `[-1, 2, 4]` can infer a runtime extent while its shape *operands* remain compile-time constants. This differs from constructing a shape list from runtime integer values.

## Tensor layout and storage semantics

A tensor's **strides** specify the storage step for advancing one index along each dimension. For a contiguous `[3, 4]` tensor, strides are `[4, 1]`: move one element to advance a column and four to advance a row. A transpose or a slice can have the same logical shape as another tensor but a different storage traversal.

Here **dense** or **contiguous** means accepted by PyTorch's default `is_contiguous()` check. All ordinary PyTorch tensors have strides, even contiguous ones. The informal distinction between “non-strided” and “strided” conversions means contiguous versus noncontiguous inputs here; it does not mean `torch.strided` versus sparse tensors. A channels-last tensor may be dense in another sense while failing this default-contiguous requirement.

The compiled tensor interface carries shapes and element types, not arbitrary PyTorch stride vectors. [`_SegmentConverter._tensor_import`](../python/src/kashi/iree_reassembly.py) inserts `aten.contiguous` for executable segment imports: this is a no-op on contiguous inputs and packs noncontiguous inputs when needed. A contiguous view can still begin at an offset that violates a compiled binding's pointer alignment. Dispatch reassembly uses the launcher's per-binding alignment requirements to copy only inputs needing realignment; already-aligned tensors are reused. [`_create_kernel`](../python/src/kashi/iree_dispatch.py) still rejects noncontiguous or misaligned bindings from callers that invoke the lower-level launcher directly.

Input-free dispatches use the imported graph's source device because no tensor argument exists to infer it.

For example, dispatch reassembly preserves an already aligned view and packs a misaligned one before launch:

```python
# Before binding alignment is applied:
kernel(contiguous_view)
# After binding alignment is applied:
kernel(_aligned_binding(contiguous_view, required_alignment))
```

There are two independent obligations:

1. **Supported layout:** the compiled representation must address the intended elements and preserve any observable layout behavior.
2. **Supported storage semantics:** replacing driver operations with compiled values must not break shared-storage writes, tensor identity, or observable returned metadata.

Packing an input is useful for value-only arithmetic. It is not a general proof that a stride-sensitive conversion or an observable alias can move into a segment. Likewise, fresh output storage proves independence from the input, not that the input's arbitrary strides can be passed directly to a dense kernel.

### Dtype conversions

A **memory format** is a PyTorch storage-order option, such as contiguous order or channels-last order. `Preserve` asks PyTorch to preserve the input's layout where supported; it does not require the result to be default-contiguous.

[`isLayoutPreservingDtypeCast`](../cpp/lib/iree_dtype_cast.h) supplies the common destination-operand checks used by two different decisions below. It accepts a supported literal dtype ID agreeing with the caller's requested MLIR element type and only `None` or literal `Preserve` for memory format. Runtime dtype/format choices, explicit `Contiguous`/`ChannelsLast` requests, unknown IDs, and conflicting dtype literals do not pass these checks. This helper alone proves neither identity, fresh storage, nor contiguity.

#### Identity-cast removal

**Dtype-cast folding** means replacing a proven identity conversion with its input and erasing that conversion. `FoldIdentityDtypeCasts` in [`registration.cpp`](../cpp/plugin/registration.cpp) requires:

- Identical input/result Torch tensor types with a known element type.
- A literal destination dtype naming that element type, using the common operand checks above.
- Literal `copy=false` and no explicit memory-format change.

Abbreviated Torch IR, with scalar definitions and types omitted:

```mlir
// Before: %f32 names the same element type already used by %x.
%x = torch.aten.neg %input
%same = torch.aten.to.dtype %x, %f32, %false, %false, %none
%out = torch.aten.relu %same

// After: remove the conversion, not the surrounding computation.
%x = torch.aten.neg %input
%out = torch.aten.relu %x
```

This preserves the exact tensor object and all existing storage/layout relationships, so contiguity and nonescaping-use proofs are not needed. `non_blocking` is irrelevant to this no-copy, same-device identity. A same-dtype `copy=true` must remain because it requests distinct storage. Unknown operands do not establish an identity.

#### Numeric dtype changes

**Segment classification** means deciding which operations remain in the driver and which join compiled runs. [`isValueDtypeConversion`](../cpp/lib/iree_partition.cpp) permits `aten.to.dtype` in a compiled run despite its potentially aliasing schema when:

- Input and result are Torch value tensors with known, different integer/floating-point element types.
- The supported literal destination dtype agrees with the result element type.
- Memory format is `None` or literal `Preserve`.

A real dtype change cannot return the input's storage. Unlike identity folding, this exception does not require `copy=false`: the different representation already requires fresh storage. Unlike the internal-view exception, it does not require every reader to stay in the segment. Same-dtype, unknown-dtype, and nonnumeric conversions do not qualify for this exception; they follow the remaining rules.

For contiguous BF16 input, the following snippets show a removed **boundary**, not a removed conversion. Scalar definitions and types are abbreviated.

Without the exception, the driver has two calls with the conversion between them:

```mlir
%x = func.call @segment_0(%input) // Produces BF16 values.
%wide = torch.aten.to.dtype %x, %f32, %false, %false, %none
%out = func.call @segment_1(%wide)
```

With the exception, the driver's entire sequence becomes one call:

```mlir
%out = func.call @segment_0(%input)
```

The function called by that driver still computes the conversion:

```mlir
// Combined segment_0 body:
%x = torch.aten.neg %input
%wide = torch.aten.to.dtype %x, %f32, %false, %false, %none
%out = torch.aten.relu %wide
return %out
```

The numeric conversion and its rounding remain observable. IREE may fuse it with neighboring arithmetic, but partitioning itself only changes where it executes.

#### Noncontiguous dtype changes

Fresh output storage does not solve input layout. For example:

```python
x = torch.arange(12).reshape(3, 4)
y = x[:, ::2]                 # Shape [3, 2], strides [4, 2].
z = y.to(torch.float32)
```

The rows of `y` are `[0, 2]`, `[4, 6]`, and `[8, 10]`. Treating its pointer as a contiguous `[3, 2]` tensor would instead read `[0, 1]`, `[2, 3]`, and `[4, 5]`. Shape and dtype alone cannot distinguish the two layouts. `Preserve` can also retain a non-overlapping transpose's layout through conversion, so packing the input alone is not a proof of equivalent output metadata.

Before MLIR import, [`_keep_strided_dtype_changes_in_driver`](../python/src/kashi/importer.py) rewrites a `to.dtype` to `aten._to_copy` when tensor metadata establishes a noncontiguous input and a known different destination dtype. It preserves the requested destination dtype, memory format, and nonblocking option. `_to_copy` is an explicit driver boundary, so PyTorch executes the existing stride-aware conversion. This rewrite replaces the already-required allocation/conversion rather than adding a second conversion copy; a subsequent segment import can separately pack the result if necessary.

The native dtype-change predicate does **not** check strides. Its safety relies on the importer rewrite and the dense execution interface working together. Missing tensor/dtype metadata is left unchanged by that rewrite; absence of metadata is not a proof of contiguity. Native IR callers must respect the same interface contract rather than assuming the dtype predicate supplies a layout proof.

Keeping these conversions in the driver is Kashi's current conservative policy, not a fundamental inability of IREE or GPUs to convert noncontiguous tensors. Broader support needs an explicit stride/layout-aware contract and preservation of observable storage and metadata behavior.

## Internal dense views

`view`, `reshape`, `select`, and `unsqueeze` can share storage with their input. The importer marks the corresponding operations with `kashi.dense_view` only when both the input and result have tensor metadata, use `torch.strided` layout, and satisfy default `is_contiguous()`.

| Operation | Why shape alone is insufficient | Example satisfying the layout check | Example lacking the layout proof |
|---|---|---|---|
| `view` | A no-copy shape reinterpretation must follow the actual input strides. | Contiguous `[T, 8]` to `[T, 2, 4]`. | A shape-compatible view retaining gaps or transposed strides. |
| `reshape` | PyTorch may return an alias or allocate a copy depending on layout. | Contiguous `[T, 2, 4]` to `[T, 8]`. | Reshaping a transpose, even if its result becomes contiguous. |
| `select` | Dropping an axis retains the remaining axes' strides. | Selecting a whole row of contiguous `[N, M]`. | Selecting a column with stride `M`, generally noncontiguous. |
| `unsqueeze` | Adding a size-one axis does not remove existing gaps or reorder storage. | Inserting an axis into a contiguous tensor. | Inserting an axis into a transpose. |

`T`, `N`, and `M` are arbitrary extents; in `[T, 2, 4]`, each of the `T` rows contains two consecutive groups of four elements.

Density is necessary but insufficient. [`isDenseView`, `hasConstantViewParameters`, and `keepInternalViews`](../cpp/lib/iree_partition.cpp) require all of the following before removing a tentative view boundary:

- One of the four supported operation kinds, with `kashi.dense_view` and value-tensor input and result types.
- Every operand after the input tensor is a recorded constant: shape lists, selected axes/indices, or the inserted axis. A constant `-1` can still infer a runtime extent.
- The result is used, and **every** consumer is an accepted reader in the same run.

The backward reader analysis accepts operations with `HasValueSemantics` and views whose boundaries it has already removed. At a retained boundary it clears its reader set. The function return is not an accepted reader. Therefore a returned view, a view consumed by a custom operation or mutation, or even one consumer beyond another retained boundary prevents the exception. Unused views are not admitted by this exception either.

For example, `neg(x).view(...).relu()` can keep its view inside a segment because only the fresh `relu` result escapes. In contrast, `view(base); mutate(base); read(view)` must retain the shared storage and ordering: making the view an independently materialized result in an earlier segment could hide the mutation. Other view-like operations do not inherit this exception merely because they happen to be contiguous.

## Flatten/unflatten round-trip removal

The dedicated pre-partition pass is **`kashi-fold-inverse-views`**, implemented in [`cpp/plugin/fold_inverse_views.cpp`](../cpp/plugin/fold_inverse_views.cpp):

| Symbol | Responsibility |
|---|---|
| `getViewShapeFactor` | Validates constant shape lists and computes their positive explicit-size product without integer overflow. |
| `findInverseView` | Recognizes two marked dense `torch.aten.view` operations that restore the original tensor type and infer the same runtime extent. |
| `FoldInverseViews::rewriteViews` | Checks observed/escaping values, replaces the outer view with the original input, and erases dead views. |
| `createFoldInverseViewsPass` | Constructs the pass, registered in [`registration.cpp`](../cpp/plugin/registration.cpp) and scheduled by [`prePartitionOptimizations`](../cpp/lib/iree_compiler.cpp). |

Example with constant shape lists and types abbreviated:

```mlir
// Before: %heads has shape [T, 4, 256].
%flat = torch.aten.view %heads, %flat_shape {kashi.dense_view}
// %flat_shape = [-1, 1024]; %flat has shape [T, 1024].
%restored = torch.aten.view %flat, %head_shape {kashi.dense_view}
// %head_shape = [-1, 4, 256]; %restored has shape [T, 4, 256].
%out = torch.aten.relu %restored

// After, if %flat has no other users:
%out = torch.aten.relu %heads
```

Here `T` is the number of input rows, each containing four groups of 256 elements. In attention code these groups are called **heads**: independently processed feature groups for the same input item. Flattening joins the last two axes into 1024 elements; unflattening restores the groups without reordering elements.

The two shape lists must contain positive explicit extents matching their tensor types and at most one `-1` for an inferred extent. With an unknown extent, both `-1` entries infer the total element count divided by `1024 = 4 * 256`; this proves they denote the same `T`, including when `T` is zero. With fully static types, equal total element counts prove the round trip even if a `-1` has been specialized, as for single-token decode. Matching `?` type dimensions alone would not prove equality. Multiple inferred extents, explicit zero dimensions, unsupported shape expressions, mutable shape lists, or overflowing products prevent the proof.

The pass also requires ranked, nonsparse intermediate/result value-tensor types with matching element types and an original input type equal to the restored type. Both views need density markers. Conservative alias/escape scans in [`torch_ir_utils.h`](../cpp/plugin/torch_ir_utils.h) protect identities, mutations, shape-list dependencies, and returned metadata; they analyze only straight-line bodies. In particular, the outer result cannot escape to a return, and observed aliases prevent the rewrite. Size queries on the intermediate use its explicit dimensions and read the sole inferred extent from the original tensor. The equal-product proof establishes which runtime extent to read, even if the view moves it to another axis. A runtime-selected query axis is left unchanged. Other data users retain the intermediate view.

“Flatten/unflatten” describes the shape transformation, not a blanket match on every operator with those names: this pass specifically matches a pair of `torch.aten.view` operations. It **removes redundant views**; the internal-view exception above instead **retains necessary views inside one segment**.

## Segment inputs, outputs, and constants

`computeSegmentABI`, `collectConstantClosure`, and `populateSegmentBody` implement these rules:

- **Inputs:** nonconstant values defined outside the run and used inside it. Scan operations in source order and operands in operand order; the first use fixes each argument's position, with duplicates removed. A run can take values from `@main`, driver operations, or earlier segments.
- **Outputs:** results used outside the run, including by the original return. Preserve definition order, then result number within each operation, regardless of the consuming driver's operand order. Results used only inside the run, or with no users, do not become outputs.
- **Constants:** clone only the constants a segment needs, including the transitive constant dependencies of constant lists. Clone them in original source order instead of passing them as arguments. The driver retains its original constants as well.

`supportsBoundaryType` accepts Torch tensor types (`BaseTensorType`), lists, and integers as live inputs/outputs. This is a type-family gate, not a guarantee that every tensor dtype or list element type can subsequently lower or execute. For example, a runtime boolean, float, `None`, tuple, or opaque object cannot cross a compiled segment interface under this gate. The corresponding constants can still be cloned inside a segment where supported. Values confined to driver operations are not subject to this segment-interface gate.

Device literals must agree within the native source module; conflicting literals reject partitioning. Segment-local clones of `cuda*` device constants are rewritten to `cpu` for the compiler's tensor lowering, while driver constants and returned source-device provenance remain unchanged. This is an IR representation change, not a tensor transfer or a request to execute GPU work on the CPU. Executable reassembly separately requires one source tensor device when compiled segments exist, and direct dispatch rejects mixed-device tensor bindings. Partitioning does not automatically create a device-transfer plan.

## Rejection versus partitioning

A boundary means “keep this supported operation in the PyTorch driver.” It is not a catch-all recovery mechanism.

| Stage | Examples that reject compilation rather than add another segment |
|---|---|
| Native input structure | Extra top-level operations/functions, missing or multi-block `@main`, no `func.return`, nested regions, or non-Torch source operations. |
| Native classification | Missing ATen schema when a callback is supplied; unregistered ATen operations without a callback; other unrecognized/unregistered operations outside the recognized cases; constants with operands; conflicting device literals. |
| Segment construction | Unsupported live-in/live-out types or an invalid reconstructed driver. |
| Later IREE lowering/reassembly | An operation selected for compilation that IREE cannot lower, an unsupported Flow-to-FX reconstruction, or unsupported tensor/container representations. |
| Direct execution | Noncontiguous kernel bindings, mixed devices, incompatible shape/dtype metadata, or insufficient binding alignment. |

In particular, the partitioner is not a backend support probe that retries failed arithmetic as smaller segments. Native partition failures are exposed by the Python binding as `NotImplementedError`; later compilation and execution failures have their own diagnostics. See [`embedded-iree-compiler.md`](embedded-iree-compiler.md) for the surrounding compiler architecture rather than partitioning policy.

## Relevant tests

- [`cpp/tests/iree_partition.cpp`](../cpp/tests/iree_partition.cpp) and [`python/tests/test_iree_partition.py`](../python/tests/test_iree_partition.py): native rules, boundaries, interface wiring, and rejections.
- [`cpp/tests/iree_checkpoints.cpp`](../cpp/tests/iree_checkpoints.cpp) and [`cpp/tests/redundant_resize.cpp`](../cpp/tests/redundant_resize.cpp): pre-partition simplifications and placement.
- [`cpp/tests/localize_index_generators.cpp`](../cpp/tests/localize_index_generators.cpp) and [`cpp/tests/fuse_sibling_pointwise.cpp`](../cpp/tests/fuse_sibling_pointwise.cpp): constant-generator localization and safe pointwise sibling fusion.
- [`python/tests/test_embedded_iree.py`](../python/tests/test_embedded_iree.py): normalization placement before partitioning and fused normalization/rotary dispatches on supported CPU and GPU compiler targets.
- [`python/tests/test_import_fx.py`](../python/tests/test_import_fx.py), [`test_iree_execution.py`](../python/tests/test_iree_execution.py), and [`test_iree_dispatch.py`](../python/tests/test_iree_dispatch.py): importer evidence, executable layout/storage behavior, and dispatch validation.
