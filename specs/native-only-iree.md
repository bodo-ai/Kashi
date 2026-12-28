# Native-only IREE compilation

Status: Approved for implementation.

## Decision

Use one execution model: the reconstructed FX graph orchestrates native kernels. CPU uses linked LLVM CPU libraries, CUDA uses PTX, and HIP uses ROCm HSACO. No supported target needs a second, whole-module VM executable. Retire VMVX rather than maintain a separate compiler and execution path for tests.

## Compilation and public contract

- Accept only `llvm-cpu`, `cuda`, and `rocm` in the embedded compiler. Remove the VMVX enum, parser entry, target registration, build enablement, and VMVX-only passes and branches. Reject explicit `vmvx` requests as unsupported; do not silently redirect them. Require LLVM CPU codegen in Linux x86-64 and macOS arm64 builds.
- In `lowerWithCheckpoints`, preserve partitioning, Flow identities, Stream and executable-target snapshots, and HAL serialization of native executable images. Finish at HAL after emitting `kernel_manifest.json` and the target artifacts. Do not schedule later passes, lower to `end`, or translate to VM bytecode. Retain IREE phase enumeration if needed to reach HAL. Remove unused translator linkage, not compiler internals required by IREE.
- Apply that boundary to direct embedded calls and FX compilation. Driver-only graphs still skip target discovery and lowering. Preserve device selection, execution-mode validation, diagnostics and recovery. Never read, write or delete a stale `module.vmfb` in a caller-owned directory. Native failures propagate without retries through another backend.
- Delete `IreeCompilation.vmfb_path` and update every constructor and consumer in the same change. No compatibility property, replacement whole-module file or opt-in VM mode. Use the partition result to distinguish driver-only graphs. Consumers execute the returned FX graph or inspect the native manifest and its referenced files.

## Migration and acceptance

1. Move portable checkpoint, partition, diagnostic, write-failure and recovery fixtures to LLVM CPU, including `test_iree_partition.py`. Replace bytecode write failures with native artifact failures. Drop VMVX-only constant-hoisting expectations; retain coverage that native segments can access their constants. Exercise Flow identity resolution and multiple exports.
2. For each enabled target, compile a nonempty graph in a fresh directory and verify the manifest resolves to usable native artifacts without `module.vmfb`. Repeat with a directory occupying that filename; compilation must succeed without disturbing it. Verify driver-only graphs produce neither native nor VM artifacts. Test rejection of `vmvx` and successful compilation after failure.
3. Migrate `test_embedded_iree.py` runtime checks to native execution while retaining transformation assertions for redundant resizes and symbolic views. Replace the standalone compiler/runtime harness in `test_iree_sigmoid.py` with native parity tests preserving dtype, device, SiLU and addmm promotion coverage. Confirm repeated calls with different inputs match eager PyTorch and malformed native libraries still fail.
4. Replace bytecode assertions in backend, CPU execution and both Qwen integration suites with checks for actual native dispatch and numerical parity where execution is available. Keep MI300X FP8 parity mandatory. Codegen-only checks do not establish GPU execution.
5. Remove unused direct IREE VM runtime imports and dependencies after migration. Do not remove compiler bindings or transitive SDK components still required for import, lowering or native dispatch. Verify clean wheel installation and native CPU execution on both host architectures without a separate VM runtime setup.

## Verification

Run `pixi run test-cpp` with LLVM CPU fixtures enabled on both hosts. Rebuild with `pixi run python -m pip install --no-deps -e .` before running affected files with `pixi run test-python`. Run Linux GPU codegen checks and the CUDA and ROCm execution suites on their respective hardware. Treat missing CPU codegen or skipped required parity cases as failures.
