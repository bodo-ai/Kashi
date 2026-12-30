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

1. **Normalize and import FX.** [`importer.py`](../python/src/kashi/importer.py) normalizes the FX graph and converts it to Torch dialect MLIR. It also records tensor layout information that the partitioner uses to decide which views can stay inside a compiled segment.
2. **Simplify imported Torch IR before partitioning.** [Pre-partition compiler passes](compiler-passes.md#pre-partition-passes) run on the unpartitioned Torch IR in order to decrease the number of partitions created in the following `partitionTorchModule`.
3. **Classify and outline.** The native partitioner produces `partitioned.mlir` with segment definitions and `driver.mlir` with their calls and retained operations.
4. **Lower segments and rebuild execution.** IREE lowers only the segment module and [post-partition compiler passes](compiler-passes.md#post-partition) optimize the segments. [`iree_backend.py`](../python/src/kashi/iree_backend.py) and [`iree_reassembly.py`](../python/src/kashi/iree_reassembly.py) splice the resulting dispatches into the reconstructed FX driver. The importer's saved output tree description restores the original nested Python result structure.

## Partitioning algorithm

The native entry point accepts one module containing only a single-block `func.func @main` ending in `func.return`. Operations inside that block, other than the return, must be Torch operations without nested regions. Unsupported structure will fail to compile.

[`classifySourceOps`](../cpp/lib/iree_partition.cpp) and the subsequent construction helpers proceed as follows:

1. Walk the source block in order. Mark tentative boundaries using the [boundary rules](#boundary-rules). Separately record `torch.constant.*` operations, Torch value-tensor literals, and lists built entirely from previously recorded constants. Exclude any list that must stay in the driver.
2. Walk the `@main` block backward to identify and remove tentative boundaries for [internal dense views](#internal-dense-views) and [internal slices of dense inputs](#internal-slices-of-dense-inputs). This lets the partitioner examine each view’s consumers first and keep the view in the same segment as its consumers rather than in the driver.
3. Walk the same block in source order, from the first operation toward `func.return`. Group operations into runs separated by the remaining boundaries. Boundary operations stay in the driver, and constants remain in a separate pool.
4. Determine each nonempty run's [inputs, outputs, and required constants](#segment-inputs-outputs-and-constants). Outline it into the segment module and add a matching private declaration to the driver module.
5. Rebuild `@main`, replacing runs with calls and cloning constants and retained boundary operations in source order. Map call results back to the original values and clone the original return with that mapping. Verify the resulting driver module.

Empty runs are not outlined, but their indices are preserved when naming segments. Consecutive boundaries can therefore produce gaps in the `segment_N` numbering; the largest suffix is not the segment count.

## Boundary rules

### Explicit driver operations

[`isExplicitBoundary`](../cpp/lib/iree_partition.cpp) recognizes these operation names and overload families:

| Operation | Why it remains in the driver |
|---|---|
| `aten.size`, `aten.sym_size` | Preserve runtime shape queries outside compiled arithmetic. Their integer results may feed later segments. |
| `aten._unsafe_view`, `aten.unsafe_split`, `aten.unsafe_split_with_sizes` | Preserve storage-sharing view/split behavior; these do not receive the internal dense-view exception. |
| `aten.clone` | Preserve explicit copying and storage identity. |
| `aten.cat` | Tensor lists are constructed in the driver, while the supported Torch-MLIR lowering requires an in-segment list construction rather than a list argument. |
| `aten._to_copy` | Preserve conversions/copies that can consume noncontiguous storage or change devices. |
| `aten.zeros`, `aten.empty`, `aten.empty_*`, `aten.new_empty`, `aten.new_empty_*` | Preserve allocated storage for later driver mutations. In particular, a custom operation may write only part of an output, so its zero initialization and later writes must refer to the same buffer. |

Opaque custom calls represented by `torch.operator` also remain in the driver, including calls whose implementations Kashi does not compile. Their placement and argument/result wiring are preserved. For example, an operation that updates a persistent model buffer must observe the original buffer, not a newly materialized tensor containing the same initial values.

### Schema and operation-trait checks

For ATen operations (`torch.aten.*`), the partitioner uses one of two checks to decide whether an operation should stay in the driver:

- When called through Kashi’s Python bindings, the partitioner uses [`schemaBoundary`](cpp/bindings/module.cpp) to look up the operation’s PyTorch schema. The schema describes the types of its arguments and results and whether they may share storage or be modified. Any alias annotation on an argument or result makes the operation a tentative boundary. The partitioner caches the lookup result by operation name. If it can’t find the schema, compilation fails even for an explicit boundary.
- When a C++ caller supplies no schema callback, the partitioner uses Torch-MLIR’s `HasValueSemantics` trait instead. If the operation lacks the trait, the partitioner marks it as a tentative boundary. If the operation isn’t registered in Torch-MLIR, compilation fails.

For other Torch operations, the partitioner skips this check for operations already marked as boundaries, constants, value-tensor literals, and list construction or unpacking. All remaining operations must be registered in Torch-MLIR. The partitioner keeps them in the driver unless they have the `HasValueSemantics` trait.

#### Exceptions to these checks

The partitioner can allow a numeric dtype change inside a segment despite the schema or trait check when all of the following hold (see [`isValueDtypeConversion`](../cpp/lib/iree_partition.cpp)):

- The input and result are Torch value tensors with known, different integer or floating-point element types.
- The literal destination dtype matches the result element type.
- Memory format is `None` or literal `Preserve`.

A real dtype change requires new storage, so the conversion cannot alias its input. This exception does not apply to `aten._to_copy`, which remains an explicit driver boundary. Same-dtype, unknown-dtype, and nonnumeric conversions do not qualify. The partitioner also revisits tentative boundaries for [internal dense views](#internal-dense-views) and [internal slices of dense inputs](#internal-slices-of-dense-inputs) to see whether each view can stay in the same segment as its consumers.

### Lists and runtime shapes

[`isDriverList`](../cpp/lib/iree_partition.cpp) distinguishes containers that the driver must assemble from compile-time constants:

- A `torch.prim.ListConstruct` stays in the driver if its element type contains tensors, including tensors inside nested lists.
- A list construction whose element type contains integers stays in the driver unless every operand is already in the constant pool. Thus a shape assembled from runtime size queries causes a boundary; a shape built entirely from integer constants does not.
- A `torch.prim.ListUnpack` stays in the driver if its element type contains tensors or its list operand is not a recorded constant.
- Other list constructions are still subject to the normal classification and later lowering constraints; these rules do not promise arbitrary container support.

A tensor can have dimensions that are unknown at compile time without creating a boundary. For example, `x.view(-1, 2, 4)` uses a constant shape list and infers the first dimension at runtime. By contrast, if `x.size(0)` is a runtime query, `x.view(x.size(0), 2, 4)` requires the driver to build the shape list at runtime.

## Tensor layout and storage semantics

A tensor's **strides** specify the storage step for advancing one index along each dimension. For a contiguous `[3, 4]` tensor, strides are `[4, 1]`: move one element to advance a column and four to advance a row. A transpose or a slice can have the same logical shape as another tensor but a different storage traversal. Here, contiguous means that PyTorch’s default `is_contiguous()` check returns `True`.

Torch IR does not preserve arbitrary PyTorch strides. The importer uses [`_LayoutNodeImporter`](../python/src/kashi/importer.py) to preserve layout evidence from FX metadata. For `view`, `reshape`, `select`, and `unsqueeze`, it adds `kashi.dense_view` when both the input and result are contiguous. For `aten.slice.Tensor`, it adds `kashi.dense_slice_input` when the input is contiguous, even if the result is strided.

### Dense BF16 cast sources

For residual RMSNorm and FP8 quantization fusion, the importer adds `kashi.dense_cast_source_device` to dtype casts whose source is a contiguous BF16 GPU tensor. The [fusion matcher](../cpp/plugin/fuse_residual_fp8_quant.cpp) bypasses those casts and passes the original activation, residual, and weight to a kernel that reads them as dense BF16 buffers on one device. The attribute's presence proves contiguity, and its value identifies the source device. If a cast lacks the attribute or the devices differ, the matcher leaves the sequence unfused.

## Internal dense views

Operations such as `view`, `reshape`, `select`, and `unsqueeze` can return tensors that share storage with their input, so the partitioner initially treats them as tentative boundaries. It can remove a view’s boundary when the importer marked it with `kashi.dense_view` and the partitioner confirms that its result is used only by accepted readers in the same run. The table shows why the operation and result shape alone don’t establish the required layout:

| Operation | Why shape alone is insufficient | Example satisfying the layout check | Example lacking the layout proof |
|---|---|---|---|
| `view` | A no-copy shape reinterpretation must follow the actual input strides. | Contiguous `[T, 8]` to `[T, 2, 4]`. | A shape-compatible view retaining gaps or transposed strides. |
| `reshape` | PyTorch may return an alias or allocate a copy depending on layout. | Contiguous `[T, 2, 4]` to `[T, 8]`. | Reshaping a transpose, even if its result becomes contiguous. |
| `select` | Dropping an axis retains the remaining axes' strides. | Selecting a whole row of contiguous `[N, M]`. | Selecting a column with stride `M`, generally noncontiguous. |
| `unsqueeze` | Adding a size-one axis does not remove existing gaps or reorder storage. | Inserting an axis into a contiguous tensor. | Inserting an axis into a transpose. |

`T`, `N`, and `M` are arbitrary extents; in `[T, 2, 4]`, each of the `T` rows contains two consecutive groups of four elements.

Passing the default contiguity check is necessary but not sufficient. [`isDenseView`, `hasConstantViewParameters`, and `keepInternalViews`](../cpp/lib/iree_partition.cpp) require all of the following before removing a tentative view boundary:

- One of the four supported operation kinds, with `kashi.dense_view` and value-tensor input and result types.
- Every operand after the input tensor is a recorded constant: shape lists, selected axes/indices, or the inserted axis. A constant `-1` can still infer a runtime extent.
- The result is used, and **every** consumer is an accepted reader in the same run.

The backward reader analysis accepts operations with `HasValueSemantics` and views whose boundaries it has already removed. At a retained boundary it clears its reader set. The function return is not an accepted reader. Therefore a returned view, a view consumed by a custom operation or mutation, or even one consumer beyond another retained boundary prevents the exception. Unused views are not admitted by this exception either.

For example, `neg(x).view(...).relu()` can keep its view inside a segment because only the fresh `relu` result escapes. In contrast, `view(base); mutate(base); read(view)` must retain the shared storage and ordering: making the view an independently materialized result in an earlier segment could hide the mutation.

## Internal slices of dense inputs

The partitioner can keep an `aten.slice.Tensor` marked with `kashi.dense_slice_input` inside a segment when the input and result are Torch value tensors, all slice parameters are constant, and the step is one. The same [reader and alias checks](#internal-dense-views) apply. Every use must stay within the run so the strided result never crosses the segment boundary.

For example, splitting a contiguous packed MLP projection of shape `[T, 2H]` along its last axis gives gate and up views of shape `[T, H]`. Each row still starts `2H` elements after the previous row. The driver can pass the packed projection once, and the compiled segment can read both halves directly to compute `silu(gate) * up`. This avoids two dense copies for both ordinary ATen slices and a decomposed SiLU-and-multiply operation. The dispatch ABI stays the same.

## Segment inputs, outputs, and constants

A segment’s interface consists of the live values it needs from outside its run, the results that must leave the run, and any constants it uses. The partitioner determines these values and builds the segment body using [`computeSegmentABI`, `collectConstantClosure`, and `populateSegmentBody`](../cpp/lib/iree_partition.cpp):

- **Inputs:** nonconstant values defined outside the run and used inside it. Scan operations in source order and operands in operand order; the first use fixes each argument's position, with duplicates removed. A run can take values from `@main`, driver operations, or earlier segments.
- **Outputs:** results used outside the run, including by the original return. Preserve definition order, then result number within each operation, regardless of the consuming driver's operand order. Results used only inside the run, or with no users, do not become outputs.
- **Constants:** clone only the constants a segment needs, including the transitive constant dependencies of constant lists. Clone them in original source order instead of passing them as arguments. The driver retains its original constants as well.

`supportsBoundaryType` allows Torch tensor types (`BaseTensorType`), lists, and integers as segment inputs and outputs. This is a preliminary type-family check: values in these families can pass it but may still fail during lowering or execution because of their dtype or list element types. Runtime booleans, floats, `None`, tuples, and opaque objects fail this interface check. Constants of those types may still be cloned inside a segment when supported, and values used only by driver operations are outside this check.

Device literals must agree within the native source module; conflicting literals reject partitioning. Segment-local clones of `cuda*` device constants are rewritten to `cpu` for the compiler's tensor lowering, while driver constants and returned source-device provenance remain unchanged. This is an IR representation change, not a tensor transfer or a request to execute GPU work on the CPU. Executable reassembly separately requires one source tensor device when compiled segments exist, and direct dispatch rejects mixed-device tensor bindings. Partitioning does not automatically create a device-transfer plan.

## Rejection versus partitioning

The following table gives examples where compilation currently fails at different stages in the pipeline rather than adding a new partition boundary/segment:

| Stage | Example |
|---|---|
| Native input structure | Extra top-level operations/functions, missing or multi-block `@main`, no `func.return`, nested regions, or non-Torch source operations. |
| Native classification | Missing ATen schema when a callback is supplied; unregistered ATen operations without a callback; other unrecognized/unregistered operations outside the recognized cases; constants with operands; conflicting device literals. |
| Segment construction | Unsupported live-in/live-out types or an invalid reconstructed driver. |
| Later IREE lowering/reassembly | An operation selected for compilation that IREE cannot lower, an unsupported Flow-to-FX reconstruction, or unsupported tensor/container representations. |
| Direct execution | Noncontiguous kernel bindings, mixed devices, incompatible shape/dtype metadata, or insufficient binding alignment. |

Native partition failures surface as `NotImplementedError`; IREE lowering and execution failures surface through their own diagnostics. See [embedded-iree-compiler.md](../specs/embedded-iree-compiler.md) for the surrounding compiler architecture.

## Relevant tests

- [`cpp/tests/iree_partition.cpp`](../cpp/tests/iree_partition.cpp) and [`python/tests/test_iree_partition.py`](../python/tests/test_iree_partition.py): native rules, boundaries, interface wiring, and rejections.
- [`cpp/tests/iree_checkpoints.cpp`](../cpp/tests/iree_checkpoints.cpp) and [`cpp/tests/redundant_resize.cpp`](../cpp/tests/redundant_resize.cpp): pre-partition simplifications and placement.
- [`python/tests/test_import_fx.py`](../python/tests/test_import_fx.py), [`test_iree_execution.py`](../python/tests/test_iree_execution.py), and [`test_iree_dispatch.py`](../python/tests/test_iree_dispatch.py): importer evidence, executable layout/storage behavior, and dispatch validation.
