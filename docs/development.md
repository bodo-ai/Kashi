# Development

This guide covers the development environment, compiler implementation, build workflows, testing, and performance profiling for Kashi.

## Table of Contents

- [Repository Layout](#repository-layout)
- [Development Environment](#development-environment)
- [Build from Source](#build-from-source)
  - [IDE Configuration](#ide-configuration)
- [IREE Execution Backend](#iree-execution-backend)
- [Formatting and Linting](#formatting-and-linting)
- [Testing](#testing)
  - [IREE Backend Tests](#iree-backend-tests)
  - [GPU and Simulator Tests](#gpu-and-simulator-tests)
  - [Coverage](#coverage)
  - [Native Mutation Testing](#native-mutation-testing)
- [Profiling](#profiling)
- [IREE Compiler SDK](#iree-compiler-sdk)
  - [Build or Update the Archives](#build-or-update-the-archives)

## Repository Layout

- `python/src/kashi/`: Python package and FX integration.
- `python/tests/`: Python API and import tests.
- `cpp/bindings/`: Python native module.
- `cpp/include/`, `cpp/lib/`, `cpp/tests/`: C++ headers, native units and tests.
- `specs/`: project specifications.

## Development Environment

The default Pixi environment selects a locked platform based on the host. GPU variants take priority over the CPU fallback:

| Platform | Requirements | Python / PyTorch |
| --- | --- | --- |
| `linux-64-cuda` | NVIDIA driver supporting CUDA 13.0, compute capability 7.5+, glibc 2.39+ | 3.14 / 2.14.0 CUDA 13.0 |
| `linux-64-rocm` | AMD GPU, compatible ROCm driver, glibc 2.39+ | 3.14 / 2.13.0 ROCm 10.1 |
| `linux-64-cpu` | glibc 2.39+ | 3.14 / 2.14.0 CPU |
| `osx-arm64-cpu` | macOS 14+ on Apple silicon | 3.14 / 2.14.0 |

All variants use vLLM 0.35.0 and IREE compiler/runtime 3.14.0. A single Python version (3.14) and the shared Linux glibc requirement avoid a [Pixi lock validation bug](https://github.com/prefix-dev/pixi/issues/7040) with differing rich-platform wheel tags. ROCm uses PyTorch 2.13 to match its upstream vLLM wheel. On CUDA, torchvision 0.29.2 and torchaudio 2.11.1 come from PyPI: vLLM pins them, and the PyTorch CUDA 13.0 index has no builds of those versions. Pixi detects AMD GPU presence but does not check ROCm driver compatibility or guarantee that the wheel supports the detected GPU; consult the [vLLM GPU requirements](https://docs.vllm.ai/en/v0.35.0/getting_started/installation/gpu/). Upstream macOS CPU support in vLLM is experimental.

On ROCm, vLLM also loads FlyDSL, whose MLIR Python bindings conflict with IREE's. Importing `kashi` makes later `iree.compiler` imports use a compatible copy of IREE's bindings, cached in `~/.cache/kashi/iree-libs` (or `$XDG_CACHE_HOME/kashi/iree-libs`). Import `kashi` before `iree.compiler`; if FlyDSL is installed, the opposite order raises an `ImportError`.

Use `pixi info` to inspect the selected platform. To select a specific compatible variant, pass `--platform`, for example `pixi run --locked --platform linux-64-cpu test-python`.

For GPU tests, pass the desired platform to both the build and test commands;
the existing environment can contain a CPU-only PyTorch even on a GPU host:

```sh
pixi run --locked --platform linux-64-cuda build
pixi run --locked --platform linux-64-cuda test-python
```

Use `linux-64-rocm` on a supported AMD host. To inspect the active PyTorch build,
run `pixi run python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.version.hip, torch.cuda.is_available())'`.

## Build from Source

Install [Pixi 0.86.0 or newer](https://pixi.sh/latest/installation/). The supported development platforms are Linux x86-64 and macOS on Apple silicon. On macOS, install Xcode Command Line Tools (`xcode-select --install`), including the Apple SDK.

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

### IDE Configuration

To enable clangd in VS Code for C/C++ development, symlink `compile_commands.json` in `build` directory if it doesn't exist.
For example:

```sh
ln -sfn build/scikit/cp314-cp314-macosx_15_0_arm64-iree-5332c68/compile_commands.json build/compile_commands.json
```

Also, add these settings to `.vscode/settings.json`:

```
{
  "C_Cpp.intelliSenseEngine": "disabled",
  "clangd.path": "${workspaceFolder}/.pixi/envs/default/bin/clangd",
  "clangd.arguments": [
    "--query-driver=${workspaceFolder}/.pixi/envs/default/bin/clang*",
    "--background-index",
    "--header-insertion=never"
  ]
}
```

## IREE Execution Backend

`kashi.iree_backend.compile_iree_backend` is a `torch.compile` backend that
imports an FX graph as Torch MLIR and sends the unpartitioned module to the
embedded native compiler. C++ outlines IREE segments and a driver that retains
custom operations and alias-sensitive PyTorch operations. The reconstructed
graph executes on CPU, CUDA, or ROCm.

Dense `view`, `reshape`, `select`, and `unsqueeze` operations with constant
parameters can stay in a segment when their results are only read inside it.
Views that escape to the caller, feed a mutation, or cross a segment boundary
still run in PyTorch to preserve aliases.

The execution mode follows the target device. If set, `KASHI_IREE_EXECUTION`
must match the selected mode.
CPU graphs use LLVM CPU code for the host and require a system linker.

- `cuda` (default on NVIDIA): launch individual IREE-generated PTX kernels.
- `hip` (default on AMD): launch individual IREE-generated HSACO kernels
  through HIP. PyTorch exposes ROCm devices through its `cuda` namespace.
- `native` (default on CPU): call CPU library workgroups synchronously on the
  calling thread.

GPU launches run asynchronously on PyTorch's current stream and can
participate in external graph capture. Kernel inputs must be contiguous and
meet the generated binding alignment requirements on all platforms.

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
unsupported operations, and compiler failures raise errors without falling
back to the ordinary backend. A ROCm-enabled embedded compiler is required:
ROCm is selected automatically when `/dev/kfd` exists, or set
`KASHI_ENABLE_ROCM=1` when building without an AMD device. An SDK built with
ROCm codegen can also compile ROCm graphs.
Direct HIP launches use `pyelftools` to validate linked HSACO exports; it is a
runtime dependency installed with Kashi.
ROCm compilation invokes IREE's packaged `iree-lld` executable. Kashi temporarily
prepends its directory to the process-wide `PATH` while compiling, then restores
the previous value; other threads launching processes can observe that change.

## Formatting and Linting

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

## Testing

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

`python -m pytest -m cuda` selects both CUDA compilation and execution tests.
The CPU test and coverage tasks still run CUDA compilation tests without a GPU.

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

Qwen3.8 FP8 parity tests cover the FX round trip and direct IREE-generated
kernel launches on supported CUDA and ROCm devices. Direct HIP requires a
ROCm-enabled embedded IREE build. The MI300X simulator job includes ROCm-marked
integration cases in its Python coverage run.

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

### IREE Backend Tests

GPU execution tests run when a matching CUDA or ROCm device is available.
Platform-independent IREE tests also run without a GPU.

To check Qwen3 inference against uncompiled vLLM on a CUDA GPU, run:

```sh
pixi run --locked test-python -v python/tests/test_iree_qwen3_integration.py
```

The test exercises direct CUDA launches using the same seeded, offline,
one-layer dummy Qwen3 model and prompts as the uncompiled reference. It checks
that IREE-generated kernels launch during each compiled graph call, including
request prefill and decode. Generation uses identical fixed token prefixes, and
assertions compare finite, full-vocabulary log-probabilities before sampling
with `rtol=1e-4`, `atol=1e-5`. They do not require identical autoregressive token
choices, which can diverge after small numerical differences. Decomposition-on
cases also require supported model operations to be rewritten. Pytest reports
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

### Qwen3.8-27B Model and Decomposition Coverage

#### Target and Test Scope

The repository's 27B target is [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8), the model used by the Runpod benchmark. The offline test configuration is based on revision `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`. It retains the published 5,120-wide hidden state, 17,408-wide feed-forward network, 248,320-token vocabulary, attention dimensions, and FP8 configuration, while reducing the text model to one gated DeltaNet layer and one full-attention layer.

As in the existing Qwen3-0.6B integration tests, the model uses deterministic dummy weights, fixed token IDs, and text-only vLLM inference. The existing 0.6B fixture is a smaller one-layer, 128-wide configuration, not the full 0.6B checkpoint. No pretrained checkpoint accuracy is tested.

#### Features and Changes

| 27B feature absent from the existing 0.6B test | Repository support added or exercised |
| --- | --- |
| BF16 Gemma-style RMS normalization computes with `1 + weight` in FP32. | The importer normalizes `Tensor.float()` to the corresponding ATen dtype conversion. |
| Gated DeltaNet uses a zero-initialized output, contiguous gate vectors, and flattened head outputs. Its convolution and recurrent caches are owned by vLLM. | The importer normalizes `torch.zeros`, `Tensor.contiguous`, and `Tensor.flatten`. IREE partitioning retains zero allocation in the PyTorch driver so the custom GDN operation can mutate the original buffer. Existing custom-operation handling preserves GDN calls and their ordering; Kashi does not replace the GDN implementation. |
| Block FP8 projections use dynamic activation quantization and 128×128 weight scales. CUDA kernels consume transposed weights and permuted scale buffers. | The importer handles `Tensor.permute` and the `aten.numpy_T` overload packet. The rebuilder decodes PyTorch memory-format values for `contiguous`. Existing vLLM FP8 quantization and scaled-matmul custom operations remain driver boundaries; they are not new Kashi kernels. |
| The target uses untied embedding and LM-head matrices and block-FP8 weights/scales. | Test initialization assigns distinct deterministic weights to each layer, sets positive scales, and initializes the large embeddings and head before vLLM converts them into kernel-specific formats. |

#### Parity Checks and Precision

`python/tests/test_qwen38_integration.py` compares separate compiled and uncompiled vLLM engines with the same seeded weights and fixed token prefixes during prefill and decode. It compares finite, full-vocabulary log-probabilities captured before sampling, rather than requiring identical autoregressive token choices. Fixing the prefixes prevents one changed token from making later comparisons use different contexts. CPU coverage includes the BF16 base architecture and, when supported, block-FP8; the CPU FP8 block kernel requires AMX and its compiled FP8 operation.

The direct CUDA/HIP FP8 cases disable activation/quantization fusion in the actual MLP down projections for both engines. This exposes the real SiLU operations while preserving FP8 projections, downstream activation quantization, and vLLM's hardware-selected GEMM implementation, including Marlin on older CUDA GPUs. Decomposition-enabled cases require those supported operations to be rewritten, retain the FP8 and hybrid-attention checks, and require real compiled launches during generation.

FX comparisons use `rtol=1e-4`, `atol=1e-5`. The direct BF16/FP8 comparisons use bounded full-vocabulary errors with `rtol=2e-2`, `atol=2e-2`, allowing intermediate rounding to differ without accepting nonfinite scores. PyTorch's BF16 reduction setting and IREE's accumulation policy remain unchanged; enabling a test variant does not imply matching reduction trees or bitwise-identical results.

The GPU test requires at least 7 GiB free and enough space for vLLM's 80% memory budget plus a 256 MiB child-context reserve. GPU tests share the session-selected visible device and run in the pytest process. CPU tests require a CPU vLLM wheel and at least 10 GiB available memory, accounting for the process's cgroup-v2 limits and their ancestors; the CPU FP8 case additionally requires AMX and vLLM's FP8 op. Hardware-dependent cases are explicitly skipped when those resources are absent.

#### Coverage Limits

The reduced model exercises one GDN layer and one full-attention layer, not all 64 layers or pretrained checkpoint accuracy. Vision/video processing and speculative multi-token prediction are not exercised by these text-only tests. CPU-only runs do not establish GPU execution correctness, and simulation does not establish physical AMD correctness. Decomposition coverage uses an explicitly unfused activation path and does not claim that fused activation/quantization operators are decomposed.

### GPU and Simulator Tests

The main pull-request workflow runs CPU tests on GitHub-hosted Linux and macOS
runners and selected CUDA and ROCm tests in separate Linux PantheonSim jobs.
Run hardware tests with a matching PyTorch build and `pytest -m cuda` or
`pytest -m rocm`. The vLLM GPU fixtures select a visible device for either
backend; individual tests may require a specific backend.

To run CUDA tests on a simulated H100 without a GPU, make sure Docker is running
and the Buildx plugin is installed (`docker buildx version` to check), then run
the following from the repository root:

```sh
pixi run --locked --no-install test-pantheonsim -k 'sigmoid and not parity'
```

The task selects `cuda` tests by default and accepts pytest options and node
IDs. It uses a Linux x86-64 container, which requires x86-64 emulation on
Apple silicon. The first run downloads the locked CUDA dependencies;
Docker's BuildKit cache can reuse them on later runs. The runner removes its
container and temporary image tag when it exits. Local ROCm simulation is
unavailable until PantheonSim releases HIPK support.

### Coverage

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
Actions combines Linux CPU and PantheonSim CUDA/ROCm Python line and branch coverage,
then uploads the merged Python XML and native reports as `coverage-reports`.
On pull requests, more than 90% of added or modified executable lines must be
covered across `python/src/kashi/`, `cpp/lib/`, and `cpp/include/`, including
GPU execution code.
Linux CPU CI sets `TRITON_INTERPRET=1` to exercise Triton-launch reconstruction
and checks reduced-precision sigmoid lowering with IREE's LLVM CPU backend;
neither replaces the CUDA execution tests.
Lines are compared against the PR base; test-only changes do not affect the
percentage.
Missing coverage data fails the check for changed C++ translation units and
Python files. With a native report present, headers without LLVM line records
contribute no executable lines.

To check local reports against a base commit, run
`python scripts/check_diff_coverage.py <base-commit>`.

### Native Mutation Testing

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

## Profiling

`scripts/profile_qwen38.py` runs the vLLM profiler on a single batch of randomly generated
prompts in offline mode. It has options for running vLLM (with `torch.compile`) using Inductor or one of Kashi's backends.
It also has options for configuring batch size, input lengths, output lengths, and CUDA Graphs.

For example, to run the legacy vLLM model with the Inductor backend on a B200 GPU (CUDA Graphs ON), use:

``` shell
python scripts/profile_qwen38.py --platform B200
```

To run vLLM in eager mode with the latest model definition (CUDA Graphs ON), use:

``` shell
python scripts/profile_qwen38.py --platform B200 --use-eager-vllm
```

To run Kashi's IREE CUDA backend (CUDA Graphs ON), use:

``` shell
IREE_CUDA_TARGET=sm_89 python scripts/profile_qwen38.py --platform B200 --use-kashi
```

Setting `IREE_CUDA_TARGET` is required on Hopper or newer since IREE does not support those architectures yet.
Profiles are written to
 `profiles/<PLATFORM>_<BACKEND>_Qwen3.8-27B-FP8_cudagraphs-<GPU_GRAPHS>_bs-<BATCH_SIZE>_in-<INPUT_LEN>_out-<OUTPUT_LEN>`.
The profile dir contains PyTorch Dynamo and Inductor outputs, timings, and Kashi IREE artifacts.

## IREE Compiler SDK

CMake uses the published IREE SDKs, including LLVM CPU codegen, by default on
Linux x86-64 and on arm64-only macOS 26 or newer builds that do not target an
older macOS. Other configurations, including builds that request both CUDA
and ROCm, default to building IREE from source. CI explicitly selects the
published SDKs.

Set `KASHI_USE_PUBLISHED_IREE_SDK` to `ON` or `OFF` in the environment to
override the default for a fresh build, or pass the option with `-D` to change
an existing CMake build. To use a locally extracted SDK instead, pass
`-DKASHI_IREE_SDK_DIR=/path/to/iree-sdk`.
Published downloads are SHA-256 verified and cached in `~/.cache/kashi/iree-sdk`
(or `$XDG_CACHE_HOME/kashi/iree-sdk`).
For an editable reinstall, pass these CMake options through `CMAKE_ARGS`.

### Build or Update the Archives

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
Linux x86-64 CPU, CUDA, and ROCm SDKs and the macOS arm64 CPU SDK. It uploads
the archives and SHA-256 files as run artifacts.
To publish, upload verified archives to the SDK bucket at
`<IREE revision>/<SHA-256>/kashi-iree-sdk-<system>-<arch>-<backend>.tar.zst`,
then update `cmake/iree-sdk.json`. When changing the IREE revision, also grant
anonymous HTTPS object reads for the new revision prefix. Keep older objects
so older branches and rollbacks continue to work.
