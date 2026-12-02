# Kashi

An experimental ML compiler that captures PyTorch FX graphs, translates them to MLIR, and reconstructs executable FX graphs. The project includes a PyTorch compilation backend and integration with vLLM.

## Development setup

Install [Pixi 0.82.0 or newer](https://pixi.sh/latest/installation/). The supported development platforms are Linux x86-64 and macOS on Apple silicon. On macOS, install Xcode Command Line Tools (`xcode-select --install`), including the Apple SDK.

```sh
pixi install --locked
pixi run python -c 'import kashi._native'
```

Pixi installs the project in editable mode. Python source changes are picked up
automatically. After changing C++ or CMake files, rebuild and reinstall the
native extension for the selected Pixi platform with:

```sh
pixi run --locked build
```

This task uses an isolated Python build environment. `test-cpp` configures and
builds the native test binary itself; PantheonSim is a separate optional build.

Build a wheel with `pixi run python -m build --wheel`. Standard Python build tools also work without Pixi when the required compiler and build tools are available.

### IREE compiler SDK

CMake downloads the pinned IREE SDK by default on Linux x86-64 and compatible
macOS arm64 builds (macOS and deployment target 26 or newer). It verifies
SHA-256 before extraction and shares the extracted SDK across build trees in
`~/.cache/kashi/iree-sdk` (or `$XDG_CACHE_HOME/kashi/iree-sdk`). Downloads are
anonymous; neither developers nor CI need AWS credentials.

Linux uses the CUDA codegen SDK by default. Set `KASHI_DISABLE_CUDA=1` to use
the CPU SDK. Neither SDK needs a GPU to build the extension or run compiler-only
tests. Use `-DKASHI_USE_PUBLISHED_IREE_SDK=OFF` to build IREE from source, or
`-DKASHI_IREE_SDK_DIR=/path/to/iree-sdk` to use an already extracted SDK.
For an editable reinstall, pass these CMake options through `CMAKE_ARGS`.

#### Build or update the archives

From a Pixi shell, build an uninstrumented Release Ninja configuration with
native tests enabled. Use the same toolchain and sysroot as its consumers.
On macOS, pass `-DCMAKE_OSX_ARCHITECTURES=arm64` and explicitly select the
minimum deployment target for the archive.

```sh
cmake -S . -B build/sdk-producer -G Ninja \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_BUILD_TYPE=Release -DKASHI_BUILD_TESTS=ON -DKASHI_IREE_SDK_DIR= \
  -DKASHI_USE_PUBLISHED_IREE_SDK=OFF \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" -DPython_EXECUTABLE="$CONDA_PREFIX/bin/python" \
  -Dnanobind_DIR="$(python -m nanobind --cmake_dir)"
cmake --build build/sdk-producer --target _native kashi_native_tests
python scripts/package_iree_sdk.py build/sdk-producer build/kashi-iree-sdk.tar.zst
shasum -a 256 build/kashi-iree-sdk.tar.zst
mkdir -p build/sdk-extract
tar --zstd -xf build/kashi-iree-sdk.tar.zst -C build/sdk-extract
```

On Linux, CUDA codegen is enabled by default. Build and consume the CPU SDK
with `KASHI_DISABLE_CUDA=1`; leave it unset for CUDA. Use separate build and
extraction directories for the two variants. The CUDA producer needs IREE's
CUDA toolkit dependencies (IREE downloads them if not provided); the SDK
consumer does not need the toolkit or a GPU for compiler-only use. The CUDA
SDK carries the notice for the libdevice bitcode embedded in its libraries.

In a fresh CMake build directory, pass
`-DKASHI_IREE_SDK_DIR="$PWD/build/sdk-extract/iree-sdk"` with the same toolchain
and deployment target or Linux sysroot. For an editable reinstall, pass that
option through `CMAKE_ARGS` so it overrides any cached CMake value:

```sh
CMAKE_ARGS="-DKASHI_IREE_SDK_DIR=$PWD/build/sdk-extract/iree-sdk" \
  pixi run python -m pip install --no-deps -e .
```

The SDK includes upstream libraries, not Kashi's plugin object. The consumer
compiles that object and resolves the builtin registration symbol expected by
IREE's plugin manager. Rebuild the SDK when the IREE pin, toolchain, build flags,
or builtin registration contract changes, not for ordinary Kashi pass edits.

The manual **IREE SDK archives** GitHub Actions workflow builds and verifies
both Linux variants and uploads the archives and SHA-256 files as run artifacts.
To publish, upload verified archives to the SDK bucket at
`<IREE revision>/<SHA-256>/kashi-iree-sdk-<system>-<arch>-<backend>.tar.zst`,
then update `cmake/iree-sdk.json`. When changing the IREE revision, also grant
anonymous HTTPS object reads for the new revision prefix. Keep older objects
so older branches and rollbacks continue to work.

## vLLM and MLIR development

The default Pixi environment selects a locked platform based on the host. GPU variants take priority over the CPU fallback:

| Platform | Requirements | Python / PyTorch |
| --- | --- | --- |
| `linux-64-cuda` | NVIDIA driver supporting CUDA 13.0, compute capability 7.5+, glibc 2.39+ | 3.12 / 2.14.0 CUDA 13.0 |
| `linux-64-rocm` | AMD GPU, compatible ROCm driver, glibc 2.39+ | 3.12 / 2.13.0 ROCm 10.0 |
| `linux-64-cpu` | glibc 2.39+ | 3.12 / 2.14.0 CPU |
| `osx-arm64-cpu` | macOS 14+ on Apple silicon | 3.12 / 2.14.0 |

All variants use vLLM 0.33.0 and IREE compiler/runtime 3.14.0. Python 3.12 and the shared Linux glibc requirement avoid a [Pixi lock validation bug](https://github.com/prefix-dev/pixi/issues/7040) with differing rich-platform wheel tags. ROCm uses PyTorch 2.13 to match its upstream vLLM wheel. Pixi detects AMD GPU presence but does not check ROCm driver compatibility or guarantee that the wheel supports the detected GPU; consult the [vLLM GPU requirements](https://docs.vllm.ai/en/v0.33.0/getting_started/installation/gpu/). Upstream macOS CPU support in vLLM is experimental.

Use `pixi info` to inspect the selected platform. To select a specific compatible variant, pass `--platform`, for example `pixi run --locked --platform linux-64-cpu test-python`.

For GPU tests, pass the desired platform to both the build and test commands;
the existing environment can contain a CPU-only PyTorch even on a GPU host:

```sh
pixi run --locked --platform linux-64-cuda build
pixi run --locked --platform linux-64-cuda test-python
```

Use `linux-64-rocm` on a supported AMD host. To inspect the active PyTorch build,
run `pixi run python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.version.hip, torch.cuda.is_available())'`.

## Formatting and linting

Run all check-only tasks with `pixi run --locked lint`. The Linux CI job
runs the same command on pushes and pull requests.

| Language | Rewrite formatting | Check formatting | Lint |
| --- | --- | --- | --- |
| Python (`python/`, `scripts/`) | `pixi run --locked format-python` | `pixi run --locked check-format-python` | `pixi run --locked lint-python` |
| C++ (`cpp/`) | `pixi run --locked format-cpp` | `pixi run --locked check-format-cpp` | `pixi run --locked lint-cpp` |

Ruff handles Python formatting and linting. C++ uses clang-format with
LLVM style and clang-tidy on the project targets in `build/lint-cpp/`.
Clang-tidy reports unused direct C++ includes, checks project headers included
by those targets, and treats reported warnings as errors.
Run `pixi install --locked` before using the hooks; they use the installed tools.
The `clang-tidy` pre-commit hook runs the same CMake lint task on C++ changes.
The first run builds the pinned IREE dependencies; later runs reuse that build.
Set `KASHI_LINT_BUILD_DIR` to reuse an existing compatible Ninja build.

## Qwen3 with vLLM

Use the FX-to-MLIR-to-FX backend with vLLM's Qwen3 models. This example uses
dummy weights.

```sh
VLLM_USE_AOT_COMPILE=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 pixi run python - <<'PY'
from vllm import LLM, SamplingParams
from vllm.config import CompilationConfig, CompilationMode

llm = LLM(
    model="Qwen/Qwen3-0.6B",
    load_format="dummy",
    seed=42,
    max_model_len=128,
    kv_cache_memory_bytes=256 * 1024 * 1024,
    compilation_config=CompilationConfig(
        mode=CompilationMode.DYNAMO_TRACE_ONCE,
        backend="kashi.backend.compile_fx",
    ),
)
print(llm.generate(["Hello, my name is"], SamplingParams(max_tokens=4, temperature=0))[0].outputs[0].text)
PY
```

The backend runs the rebuilt FX graph in PyTorch.
The importer supports dtype-only `Tensor.to(dtype)` conversions, including the
casts captured in CPU Qwen3 graphs; device and tensor overloads are not supported.
CPU RMS normalization and gated-activation operations are also normalized to ATen.
Non-scalar integer tensor indexing, used for CPU rotary-embedding caches, is
normalized to ATen advanced indexing and preserves negative and multidimensional
indices.

## Experimental IREE GPU execution

`kashi.iree_backend.compile_iree_backend` is a `torch.compile` backend that
imports an FX graph as Torch MLIR and sends the unpartitioned module to the
embedded native compiler. C++ outlines IREE segments and a driver that retains
custom operations and alias-sensitive PyTorch operations. The reconstructed
graph executes on CUDA or ROCm. The existing `kashi.backend.compile_fx` continues
to provide the direct FX-to-MLIR-to-FX round trip.

Set `KASHI_IREE_EXECUTION` before compilation to select the execution mode.
Native launches run asynchronously on the caller's PyTorch stream and avoid
the IREE bridge's segment synchronization. IREE runtime execution can instead
manage work within a segment, for example by coalescing allocations. Kashi does
not create GPU graphs itself; native launches can participate in external graph
capture and replay, while runtime execution cannot.

- `cuda` (default on NVIDIA): launch individual IREE-generated PTX kernels.
- `native` (default on AMD): launch individual IREE-generated HSACO kernels
  through HIP. PyTorch exposes ROCm devices through its `cuda` namespace.
- `iree`: execute each compiled segment through the IREE VM runtime. This mode
  synchronizes the calling stream and copies fresh results device-to-device
  into PyTorch-owned buffers. It does not support graph capture; for vLLM,
  set `cudagraph_mode=CUDAGraphMode.NONE`.

Native-mode kernel inputs must be contiguous and satisfy generated binding
alignment requirements on both platforms.

For FP16 and BF16 sigmoid, the IREE backend computes in FP32 and casts back
before consumers, matching PyTorch's intermediate precision and rounding.

```python
import torch
from kashi.iree_backend import compile_iree_backend

model = torch.compile(lambda x: torch.ops.aten.relu.default(x), backend=compile_iree_backend)
result = model(torch.randn(8, device="cuda"))
```

For vLLM, use `backend="kashi.iree_backend.compile_iree_backend"` with
`CompilationMode.DYNAMO_TRACE_ONCE`. The backend keeps temporary compiler
artifacts for the lifetime of the compiled callable. To inspect persistent
artifacts and the reconstructed graph, call `compile_iree_fx(gm, output_dir=...)`
directly. `IREE_CUDA_TARGET` and `IREE_ROCM_TARGET` override automatic CUDA
and ROCm architecture selection, respectively. Unknown execution modes,
unsupported operations, and compiler failures raise errors; neither mode
silently falls back to the ordinary backend. A ROCm-enabled embedded compiler
is required: ROCm is selected automatically when `/dev/kfd` exists, or set
`KASHI_ENABLE_ROCM=1` when building without an AMD device. The published IREE
SDK is CUDA/CPU-only, so ROCm builds compile IREE from source by default.
ROCm compilation invokes IREE's packaged `iree-lld` executable. Kashi temporarily
prepends its directory to the process-wide `PATH` while compiling, then restores
the previous value; other threads launching processes can observe that change.

GPU execution tests run when a matching CUDA or ROCm device is available.
Platform-independent IREE tests also run without a GPU.

To check Qwen3 inference against uncompiled vLLM on a CUDA GPU, run:

```sh
pixi run --locked test-python -v python/tests/test_iree_qwen3_integration.py
```

The two cases exercise direct CUDA launches (`cuda`) and IREE VMFB execution
(`iree`). They use the same seeded, offline, one-layer dummy Qwen3 model and
prompts as the uncompiled reference, and check that IREE executes during each
compiled graph call, including request prefill and decode. The assertions in
`python/tests/test_iree_qwen3_integration.py` and `assert_outputs_match` in
`python/tests/vllm_test_utils.py` compare generated token IDs exactly and the
selected-token log-probabilities with `rtol=1e-4`, `atol=1e-5`. Pytest reports
pass or failure; it does not print the compared values. The vLLM tests run in
the pytest process and share one session-selected GPU within
`CUDA_VISIBLE_DEVICES`; vLLM receives its visible ordinal via `device_ids`.
This is coverage for that test model and those inputs, not a proof for every
model or checkpoint. Without CUDA or sufficient free GPU memory the cases are
skipped. To test individual
operations and mutation semantics against eager PyTorch, run:

```sh
pixi run --locked test-python -v python/tests/test_iree_execution.py
```

### GPU and simulator tests

The main pull-request workflow runs the Python suite on GitHub-hosted Linux and
macOS runners; neither currently supplies a GPU. When that suite runs on a host
with an accessible GPU and the matching PyTorch build, its GPU backend tests run
on that device instead of being skipped. The vLLM GPU integration fixtures
currently require NVIDIA CUDA. Linux CI also sets `TRITON_INTERPRET=1`.
PantheonSim runner tests are skipped on macOS; its manual CI job is Linux-only.

For focused backend tests, `scripts/test_gpu_simulator.py` can use a physical
GPU or PantheonSim on Linux. For both simulated backends, prepare separate CUDA
and ROCm Python environments with pytest, PyTorch, vLLM, IREE compiler/runtime,
pip, scikit-build-core, nanobind, CMake, Ninja, and a C++ toolchain. PantheonSim
needs a source checkout, a system GCC C++20 toolchain, and CUDA toolkit headers
matching the CUDA PyTorch runtime. Build its CLI and both vendor shims with:

```sh
git clone https://github.com/pantheongpu/pantheonsim.git /path/to/pantheonsim
PANTHEONSIM_SOURCE=/path/to/pantheonsim pixi run --locked build-pantheonsim
```

The build is written to `build/pantheonsim`; `PANTHEONSIM_BUILD_DIR` overrides
that location. `PANTHEONSIM_CC` and `PANTHEONSIM_CXX` override the default
`/usr/bin/gcc` and `/usr/bin/g++` compilers. Then install this checkout into
each vendor environment and run:

```sh
CUDA_PYTHON=/path/to/cuda/bin/python
ROCM_PYTHON=/path/to/rocm/bin/python
VGPU="$PWD/build/pantheonsim/vgpu"

CMAKE_ARGS=-DKASHI_ENABLE_ROCM=OFF "$CUDA_PYTHON" -m pip install --no-deps --no-build-isolation -e . -Cbuild-dir=build/scikit-simulator-cuda
KASHI_DISABLE_CUDA=1 CMAKE_ARGS=-DKASHI_ENABLE_ROCM=ON "$ROCM_PYTHON" -m pip install --no-deps --no-build-isolation -e . -Cbuild-dir=build/scikit-simulator-rocm
"$CUDA_PYTHON" scripts/test_gpu_simulator.py --backend cuda --python "$CUDA_PYTHON" --simulator "$VGPU" --mode simulator
"$ROCM_PYTHON" scripts/test_gpu_simulator.py --backend rocm --python "$ROCM_PYTHON" --simulator "$VGPU" --mode simulator
```

`--mode simulator` forces PantheonSim even when a physical GPU is available.
The default `--mode auto` prefers a usable physical device; `--mode physical`
requires one. The runner fails if a selected GPU test is skipped.

To run both simulated backends on GitHub, provision a self-hosted Linux x64
runner labeled `kashi-gpu-tests` with the same two environments and PantheonSim.
In **Actions → Tests → Run workflow**, select the branch and enter the absolute
CUDA Python, ROCm Python, and `vgpu` paths. Alternatively:

```sh
gh workflow run test.yml --ref <branch> \
  -f cuda_python=/path/to/cuda/bin/python \
  -f rocm_python=/path/to/rocm/bin/python \
  -f simulator=/path/to/pantheonsim/build/vgpu
```

The manual job installs this checkout into both environments and runs the CUDA
and ROCm matrix entries independently; it always forces simulator mode. The
workflow must exist on the repository's default branch for manual dispatch.
Simulation is functional coverage, not a substitute for physical GPU testing.
For ROCm simulation the runner creates a temporary PyTorch/ROCm library overlay
so that the wheel uses the simulator's HIP runtime without modifying the wheel.
The pinned ROCm 10 PyTorch wheel also requires a PantheonSim build with HIPK/
KPack device-code support; older builds cannot load its bundled kernels.

## Tests

The Pixi environment supplies PyTorch, IREE, vLLM, pytest, Catch2 v3, CMake, Ninja, nanobind, Python, and a C++ compiler. A GPU is not required on CPU platforms.

Run the basic suites from the repository root:

```sh
pixi install --locked
pixi run --locked build
pixi run test-python
pixi run test-cpp
```

Python tests import the editable installation. Select a single test with
`pixi run test-python python/tests/test_import.py::test_native_extension_imports`.
Reinstall the editable package after C++ changes as shown above; the native
test command configures and builds its own tree on each run. Until genuine
C++ tests are added, it reports `no native tests yet` rather than claiming
that an empty suite passed.

Linux CPU CI sets `TRITON_INTERPRET=1` for the Python coverage run because
vLLM's Triton CPU sampler can fail with an illegal instruction on some CI
processors. The vLLM Qwen3 parity test still runs, but this job does not test
Triton's native CPU JIT. In a Linux CPU Pixi environment, reproduce that test:

```sh
TRITON_INTERPRET=1 pixi run --locked test-python python/tests/test_qwen3_integration.py
```

`python/tests/test_qwen38_integration.py` exercises a full-width, two-layer
Qwen3.8-27B dummy model: one Gated DeltaNet layer followed by one full-attention
layer. The original model repeats three Gated DeltaNet layers and one
full-attention layer; the reduced model fits on smaller test GPUs and does not
load pretrained weights.

On CPU, the test initializes attention output only when vLLM skips attention
during its dummy profiling pass. Real prefill and decode use vLLM's normal
attention implementation.

Captured Triton launches remain driver operations and use PyTorch's
process-local kernel table; their reconstructed graphs are not portable to a
different process.

For native test selection, first run `pixi run test-cpp` to configure and
build, then use `pixi run ctest --test-dir build/test-cpp -C Debug -R '<test-name>'
--output-on-failure --no-tests=error`.

Put native units in `cpp/lib/`, public headers in `cpp/include/`, and Catch2
test sources in `cpp/tests/` (`.cpp`, `.cc`, or `.cxx`). CMake links the units
into `kashi_core`, links tests against that library and Catch2, and
registers each Catch2 case with CTest. If test sources exist but no cases are
discovered, the command fails.

## Coverage

The Linux GitHub Actions job collects coverage during its normal test run.
Run the same commands locally:

```sh
pixi run --locked coverage-python
pixi run --locked -e cpp-coverage coverage-cpp
```

Python coverage measures line and branch coverage of `kashi`. The C++ task
uses the locked Linux x86-64 Clang/LLVM environment and an instrumented
`build/coverage-cpp/` tree. It measures `cpp/lib/` and `cpp/include/` through
Catch2/CTest, not the native extension loaded by Python or code in dependencies.
It reports `no native tests yet` until there are native tests to run.
The native coverage build uses Release to avoid generating debug symbols for
embedded LLVM. CI removes the editable build tree after Python coverage to
leave room for the separate native build.

Reports are written to `build/coverage/`: `python.xml` and `python.md` for
Python, `cpp.txt` and (when coverage is available) `cpp.json` and `cpp.lcov` for C++. GitHub
Actions posts a summary and uploads the machine-readable reports and native
summary as `coverage-reports`. On pull requests, more than 90% of added or
modified executable lines must be covered across `python/src/kashi/`,
`cpp/lib/`, and `cpp/include/`. Linux CPU-only CI explicitly excludes the GPU
executor modules `iree_cuda.py`, `iree_hip.py`, and `iree_runtime.py` from this
gate; they remain visible in the full coverage report. The summary names any
excluded changed files.
Linux CPU CI sets `TRITON_INTERPRET=1` to exercise Triton-launch reconstruction
and checks reduced-precision sigmoid lowering with IREE's LLVM CPU backend;
neither replaces the CUDA execution tests.
All other changed source files must have coverage data. Lines are compared
against the PR base; test-only changes do not affect the percentage. Push runs
report coverage without enforcing it.
Missing coverage data fails the check for changed C++ translation units and
Python files. With a native report present, headers without LLVM line records
contribute no executable lines.

For a local GPU-inclusive changed-line check, run the coverage tasks above,
then run `python scripts/check_diff_coverage.py <base-commit>` without
`--exclude-gpu`.


## Native mutation testing

Every pull request runs Mull against added or modified C++ files under
`cpp/lib/` and `cpp/include/`, using the full contents of each selected file.
The PR check fails if any mutant survives across all tests. Manually dispatched
runs cover all project C++ code and report survivors without failing on them.
Baseline and infrastructure errors fail both modes.
CI installs only the native build dependencies and runs Mull without
installing the editable Python package. Linux mutation tests use the CUDA SDK
to exercise PTX codegen and manifest generation without a GPU. The native ROCm
manifest test requires a ROCm-enabled IREE build and `iree-lld` on `PATH`; the
published CUDA SDK used by this job does not include that compiler target.

Reports are in `build/mutation/reports/`.

Mutation testing requires Clang 19 and Mull 0.36.0 with its LLVM 19 frontend
plugin; see `.github/workflows/mutation.yml` for the pinned Linux installation.
Use the manually dispatched Linux workflow when the toolchain is unavailable locally.

## Runpod MI300X benchmark

`scripts/runpod_benchmark.py` runs the workload described in
[`specs/runpod-mi300x-vllm-benchmark.md`](specs/runpod-mi300x-vllm-benchmark.md).
It uses Python 3.10 or newer and does not require a local GPU or Docker.
It creates billable Pods; neither the deadline nor the cost estimate is a
hard spending cap. Consider a dedicated prepaid account with auto-pay disabled
and limited credits. The optional `HF_TOKEN` is sent in the Pod environment,
which is visible to users with account or API access.

```sh
export RUNPOD_API_KEY=...
python scripts/runpod_benchmark.py run --output-dir ./results
python scripts/runpod_benchmark.py run --profile --output-dir ./results
```


To wait for availability locally, add `--wait-for-capacity MINUTES` to
`run`. The wait is bounded and occurs before Pod creation;
the benchmark's own deadline starts afterward. The catalog does not reserve
capacity, so placement can still fail. No Runpod queued deployment is created.

The command defaults to MI300X, then MI350X when the first
is unavailable. Override the order with, for example:

```sh
python scripts/runpod_benchmark.py run --gpu 'AMD Instinct MI350 OAM' 'AMD Instinct MI300X OAM'
```

Selection uses a catalog snapshot and does not reserve a GPU. A rejected or
ambiguous create is not retried on another GPU. Prices may differ by GPU.

On interruption or host loss, run `python scripts/runpod_benchmark.py recover`
before another paid run. The controller also reconciles its durable local
journal automatically at startup. If cleanup cannot be confirmed, inspect
and terminate the exact Pod in the [Runpod console](https://www.runpod.io/console/pods).
After independently verifying termination, clear an unresolved entry with
`python scripts/runpod_benchmark.py attest RUN_ID --name EXACT_POD_NAME`.
The watchdog cannot stop a Pod whose container never starts or whose API is
unreachable; such a Pod may continue billing until manually terminated.

The output directory contains a `.tar.gz` artifact and a JSON cleanup sidecar.
Inspect the manifest and benchmark JSON with `tar -xzf FILE.tar.gz` and a JSON
viewer. Open compressed profiling traces directly in [Perfetto](https://ui.perfetto.dev/).
Files marked `partial` are diagnostics, not successful benchmark results.

## Layout

- `python/src/kashi/`: Python package and future FX integration.
- `python/tests/`: Python API and import tests.
- `cpp/bindings/`: Python native module.
- `cpp/include/`, `cpp/lib/`, `cpp/tests/`: C++ headers, native units and tests.
- `specs/`: project specifications.
