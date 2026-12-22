# Extract dispatch metadata once, from compiler IR

Status: proposed for review. Scope: direct IREE CPU, CUDA and HIP dispatch.

## Decision

The embedded compiler produces one complete launch description per export in `kernel_manifest.json`. Shared code reads typed Flow, Stream and HAL operations at the existing checkpoints. Each backend checks its own calling convention and resolves the linked image and entry. Python binds the description to a launcher once, then supplies tensors, scalars and workload values at each call.

**Compile grid calculations rather than interpreting them.** Store constant workgroup counts directly in the manifest. Compile all dynamic count regions ahead of time into one host library per compilation, independent of the kernel backend. Neither the manifest nor Python needs an instruction set for MLIR arithmetic.

**No regex parsing anywhere in dispatch metadata extraction.** Do not replace regexes with line splitting, balanced-delimiter scanners or matching against printed types, attributes or SSA names. Use MLIR operations, types, attributes, symbol tables and use-def chains. Use format readers for executable images. Treat PTX as an opaque image, not a source of dispatch metadata.

This replaces the earlier binding-only proposal. Moving alignments into the manifest alone would leave Python parsing function signatures, offset expressions, launch attributes and affine maps. Today `_metadata` reads three MLIR files per export, asks a loader for both code and alignments, and returns a twelve-element tuple. `_grid` parses the count region again on every call. Neither the printer nor the loader should define the dispatch ABI.

## Ownership

| Owner | Produces or consumes | Does not own |
| --- | --- | --- |
| Shared native extraction | Original and stable identities, logical signature, physical layout, offset slots, launch geometry, host grid library, final manifest | Kernel image formats, driver calls |
| Native backend | Target ABI checks, stronger alignment requirements, linked file and entry | Flow argument mapping, offset analysis, grid evaluation, JSON layout |
| Shared Python dispatch | Validated export record, tensor checks, result allocation, scalar packing, host grid calls and result checks | Compiler IR, image inspection, driver symbol lookup |
| Python backend | Loaded code and launch state, runtime compatibility checks, execution | Discovering or returning dispatch metadata |

Keep [FX reassembly](../python/src/kashi/iree_reassembly.py) responsible for **call-site** data: actual arguments, workload, dynamic argument dimensions, result shapes and dtypes, and tied operands. Two calls to the same export share its description, not their runtime values or outputs. `flow.mlir` remains the authoritative input to the existing MLIR-based FX reconstruction. Direct kernel construction needs the manifest, kernel image and, for dynamic grids only, the host grid library. It never reads `flow.mlir` or `phases/`.

## One compiler traversal per checkpoint

 Extend the [embedded pipeline](embedded-iree-compiler.md) in `cpp/lib/iree_compiler.cpp` and the join in `cpp/lib/kernel_manifest.cpp`. Keep one collection of export records local to the invocation. Copy facts that must survive lowering; never retain operations, values or blocks across checkpoints. Compile the grid module at the ExecutableTargets checkpoint without rerunning the IREE pipeline, reparsing a dump or passing compiler handles to the stock Python bindings.

1. **Flow.** Save the snapshot before renaming. In `identifyKernels`, resolve each export's function reference in its own executable, including aliases. Record the ordered function signature and original `(executable, export)` key alongside the collision-free stable name. Read dispatch tensor access, ranked shape and element type from the type, and scalar kind from scalar types. Reject unsupported types here.
2. **Stream.** Resolve the function by stable identity. Number `!stream.binding` and `i32` arguments independently, in encounter order. Read `stream.alignment` by binding ordinal. Trace each `stream.binding.subspan` byte offset through SSA to its constant word ordinals. Verify the layout against the Flow signature.
3. **ExecutableTargets.** Resolve the matching HAL export and read its workgroup size, local memory and count region. Extract the count calculation once as described below. Give the selected backend access to its lowered function for target-only checks. Missing GPU block dimensions are an error; only CPU may default an omitted size to `[1, 1, 1]`. Absent local memory means zero bytes.
4. **Linked HAL.** Let the selected backend decode its binaries and report linked entries keyed by stable identity. Join them to the collected records, check counts and alignments, then write the manifest once. Reject missing or ambiguous matches. Never join by traversal order, file order, identical signatures or an assumption that the stable name equals the final entry.

Keep `capturePhase` dumps available for diagnostics, but independent of extraction. A driver-only graph still needs no manifest. VMVX does not enter the direct-launch path.

### Offset words

For separate tensor allocations the byte offset is zero. Mark a word as zero-fill only if the compiler proves that it serves exclusively as an allocation offset and that zeroing the contributing words reconstructs zero. Follow casts, integer reconstruction and the corresponding operand **per result** of `util.assume.int`. Follow uses through intermediate operations; a subspan's offset operand is an allowed endpoint, not its dynamic dimensions or the kernel payload. Reject a nonzero fixed offset, an unproven expression or a word also used in computation. Never infer offset positions by subtracting argument counts.

## Export contract

Keep the nested `manifest[executable][export]` lookup and `stable`, `file`, `entry` fields. The following record describes a kernel with one dynamic input, an `i32` scalar and an untied output. Its workload supplies the element count. The second constant word is an allocation offset, not another scalar.

```json
{
  "stable": "kashi_kernel_0",
  "file": "kernel_0.ptx",
  "entry": "linked_entry",
  "arguments": [
    {"access": "readonly", "shape": [null], "element": "f32"},
    {"scalar": "i32"},
    {"access": "writeonly", "shape": [null], "element": "f32"}
  ],
  "binding_alignments": [16, 8],
  "constant_count": 2,
  "offset_words": [1],
  "workgroup_size": [64, 1, 1],
  "local_memory_bytes": 0,
  "grid": {
    "file": "grid.so",
    "entry": "kashi_grid_0",
    "workload_count": 1
  }
}
```

- `arguments` follows the Flow function, including trailing output bindings. A tensor has access `readonly`, `writeonly` or `readwrite`, nonnegative static extents or `null` for dynamic extents, and a supported element kind. Preserve the existing signless integer dtype rules. Scalars are `i32`, `f32`, `i64` or `index`.
- `binding_alignments` has one positive power-of-two byte value per physical binding. Its length is the binding count; do not store a second count. Check it against both the tensor signature and the backend ABI. Use `[]` for no bindings. Merge valid Stream and target requirements by taking the stronger alignment at each ordinal. Use `1` only when neither imposes a stronger requirement.
- `constant_count` counts packed 32-bit words. `offset_words` contains sorted, distinct, zero-based word indices in range. Fill the other slots in Flow scalar order: one word for `i32` or `f32`, two low-word-first for `i64` or `index`. The number of available slots must match exactly. Dynamic dimension metadata does not add scalar words.
- For Stream arguments `(binding, i32, binding, i32)` in this example, binding 1 requires eight-byte alignment and word 1 is zero. Neither uses Stream argument index 1 as its source. Requirements belong to an export, never to the shared file.

### Static and dynamic grids

`grid` is either an array of three workgroup counts in XYZ order, such as `[16, 1, 1]`, or the host function reference shown above. These are **counts**, not `workgroup_size`, which describes the dimensions of one workgroup. For example, a function computing `ceildiv(n, 64)` on X and returning one on Y and Z produces `[3, 1, 1]` for workload `[129]`.

At ExecutableTargets, use the HAL export's `getWorkgroupCountBody()` and inspect the typed block arguments and `hal.return`. Require a leading `!hal.device`, followed by index workloads, and exactly three index results. Reject a missing region, a used device argument, external captures or side effects. Never substitute a dummy device or guess a grid.

- **Static:** If MLIR proves all three results constant, validate and store them directly. Do not emit a function for that export. If all grids are static, skip host code generation, linking and library loading entirely.
- **Dynamic:** Clone the calculation into a `func.func` in a separate host module using SSA mapping. Omit the unused device argument, preserve workload order and replace `hal.return` with `func.return`. Derive a unique C entry name from the stable export identity, not the linked kernel symbol. `workload_count` is the number of index arguments, excluding the device.

Lower the host module through MLIR's affine and arithmetic conversions to LLVM IR. Emit one position-independent object for the **host** architecture and link it with the bundled LLD into `grid.so` on Linux or `grid.dylib` on macOS. Resume the original IREE invocation with its HAL regions unchanged. Fail compilation before manifest publication if lowering or linking fails; never fall back to interpreting the region.

### Host ABI and safety

Export one C wrapper per dynamic grid with this signature:

```c
void kashi_grid_0(const int64_t *workload, int64_t *xyz);
```

Use 64-bit host indices. The wrapper reads exactly `workload_count` inputs and writes three results. Preserve MLIR signed and unsigned comparison semantics, signed division toward zero and affine rounding. Before lowering potentially undefined arithmetic, guard zero divisors, nonpositive divisors where positive values are required, and signed division of `INT64_MIN` by `-1`. On invalid input, avoid executing the unsafe operation and return `[-1, 0, 0]`, which cannot be a valid grid. Reject operations that cannot be lowered safely. Checking dimensions after a native divide by zero is too late.

Shared Python dispatch loads the host library once per compilation, resolves each requested entry once and keeps the handle alive with its callables. At each call, check workload arity and signed 64-bit representability before marshalling inputs. Use call-local storage for results. For both grid forms, reject any dimension outside `[0, UINT32_MAX]` before narrowing, then skip launch if any dimension is zero. CPU's narrower limits remain CPU checks. Missing libraries, unresolved symbols and invalid grids must identify the original export.

### Host linking requirements

The pinned macOS ARM64 CPU SDK prototype lowered real HAL count regions and resumed IREE compilation. macOS required linking against `libSystem` using the Apple SDK; a library without that dependency failed to load. Resolve the SDK at compilation time and diagnose missing linker inputs. Loading an existing artifact must not invoke a compiler or linker. Verify host lowering and linking separately for each published SDK variant, including Linux CUDA and ROCm builds: generating GPU code alone does not establish host codegen support.

## Backend boundaries

Share byte-array extraction, image naming and writing, stable-key uniqueness checks and final record validation. Keep schema-specific readers and diagnostics in the existing backend files. CUDA and HIP can share executable-header handling and module-ordinal bounds checks without making CPU implement a GPU module interface. Do not introduce a backend class hierarchy or a second manifest writer.

At ExecutableTargets, resolve each CUDA or HIP export to a defined LLVM function in its own variant. Require a non-variadic void function with one global pointer (address space 1) per binding followed by one `i32` per constant word. Check parameter attributes and merge LLVM pointer alignments with Stream requirements. HIP requires the ROCDL kernel marker. IREE sets the CUDA kernel calling convention later, during serialization. Trust the compiler to preserve this ABI through linking and emission; compare emitted PTX against the manifest in codegen tests.

| Backend | Native checks before publication | Runtime responsibility |
| --- | --- | --- |
| CPU | `cpu_manifest.cpp`: query the linked system library, validate its export table and compare entry counts with Stream. Use Stream alignments. | `iree_cpu.py`: verify the actually loaded library's ABI, features, imports, export pointer, counts, workgroup limits and scratch allocation. Retain library and environment for synchronous execution. |
| CUDA | `cuda_manifest.cpp`: verify the CUDA FlatBuffer, check the module index, names and argument counts, and write the selected PTX image without parsing assembly. | `iree_cuda.py`: load PTX through `cuModuleLoadData`, resolve the entry in the current context, configure shared memory and launch. |
| HIP | `hip_manifest.cpp`: verify the HIP FlatBuffer and AMDGPU HSACO with LLVM object APIs, including defined, visible global/weak dynamic function or `.kd` descriptor symbols. | `iree_hip.py`: select the compatible HIP runtime, load HSACO, resolve the entry in context and launch. |

 Keep CUDA on PTX with `--iree-cuda-use-ptxas=false`, individual images and `kernels.ptx`. No CUBIN or changes to kernel linking. Keep GPU parameter marshalling, current-stream recording and tensor lifetimes common to CUDA and HIP. Driver errors and context-scoped caches stay with their respective backends.

## Python cutover

 Read the manifest once in `compile_iree_fx`. Reuse it for FX annotations and kernel construction. Decode each requested export once into a named, immutable description instead of passing positional metadata tuples. Preserve the standalone `create_*_kernel(..., artifact_dir=...)` entry points using the same decoder. Validate required fields, integer ranges, layout consistency and either three static counts or a host library, entry and nonnegative workload count before loading code. Reject old or incomplete records with the qualified export, field and a request to recompile. There is no legacy parser fallback.

Pass loaders only the image path, entry and any required runtime compatibility facts. They return code or loaded state, never alignments. Keep the existing FX callable signature and public compilation APIs. Shared dispatch validates actual shapes, dtypes, devices, contiguity and alignment, reuses tied inputs, allocates aligned untied outputs, packs words and evaluates the grid. Errors identify the backend and original export, not a generic GPU label on CPU.

Delete the textual MLIR helpers, regex-based tensor and scalar checks, affine parser, Python PTX and ROCDL readers and duplicate Python ELF inspection. Remove `pyelftools` if no other consumer remains. Move malformed compiler-input tests to the native boundary that now rejects them; retain Python coverage for malformed records and runtime failures. Do not ship parallel extraction paths.

## Acceptance criteria

1. Compile aliased and colliding Flow symbols, renamed linked entries and multiple exports sharing one image with different layouts. Check each original key. Reject missing or ambiguous entries and mismatched backend counts before publishing a manifest.
2. Exercise interleaved bindings and constants, no bindings, no constants, multiword scalars, mixed alignments and multi-result assumptions. Reject malformed alignments, fixed nonzero offsets and offset words also used in computation. Verify aligned output allocation, tied identity and rejection of misaligned inputs before launch.
3. Construct direct kernels without Flow or phase dumps. Verify static-only compilations emit no host library and mixed compilations share exactly one across dynamic exports. Invoke real generated grid functions with different workloads, including zero and tile boundaries. Compare kernel results with PyTorch. Verify the original IREE invocation still completes.
4. Exercise 64-bit workloads, signed division, unsigned comparisons, affine symbols and rounding, invalid divisors, signed division overflow and grid bounds. Reject device-dependent regions, wrong workload arity, missing libraries and unresolved symbols. Reject malformed records before loading code. Verify host compilation, linking and loading on macOS ARM64 and Linux x86-64 with each supported SDK variant.
5. Cover missing GPU definitions, wrong parameter order, malformed LLVM signatures and attributes, invalid serialized exports, truncated HSACO and invisible or undefined symbols, and CPU library compatibility errors. Run CUDA codegen without `ptxas` and verify the PTX listing and entry signatures. Run CPU execution and separate CUDA and HIP current-stream hardware tests. Codegen alone is not GPU execution evidence.
6. Review the cutover for a single source of each fact: no regex or handwritten MLIR parser in the dispatch path, no phase-file dependency in kernel construction, no backend parsing another backend's format, no grid interpreter and no per-call artifact reads.
