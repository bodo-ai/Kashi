# PantheonSim GPU CI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run deterministic Kashi GPU smoke tests from pytest and Catch2 on simulated H100 and MI300X in PR CI.

**Architecture:** Keep local selection in the existing runners. Build with pinned dependencies, then run each backend's tests in a separate container using the published PantheonSim distribution as the runtime shim source.

**Tech Stack:** GitHub Actions, Docker, Pixi, pytest, Catch2 3, CTest, embedded IREE.

**Spec:** `specs/pantheonsim-ci.md`

## Global Constraints

- CUDA `nvidia/h100` with `sm_80` PTX (the pinned IREE lacks `sm_90`); ROCm `amd/mi300x` / `gfx942`. No GPU passthrough or privileged container.
- Digest-pin PantheonSim. Use `vgpu run` and prove shim-backed execution. Use shared CUDA runtime if linked.
- Preserve the production lock, unmarked CPU tests and coverage. Do not count compiler-only, standalone upstream probes, CPU fallback, or skips as GPU execution.
- **ROCm feasibility gate:** `compileIree` currently accepts `cuda` and `vmvx` only. `compile_iree_fx` hardcodes `target="cuda"`, the Python IREE runtime selects the CUDA driver, and the published SDK selector has no ROCm variant. A compatible wheel alone cannot satisfy Kashi-on-ROCm acceptance. Validate what the pinned IREE can compile and execute through HIP; if a Kashi ROCm backend is necessary, specify and approve that product change separately before wiring a ROCm smoke job. Do not claim two green lanes without it.

## Review Focus

- A test with both tags runs once in each GPU lane and never on CPU (Task 1 selector matrix).
- Compiler-only CUDA artifact tests remain in CPU collection (Task 1 inventory and collection assertion).
- An empty or all-skipped GPU smoke run is a failure (Task 3 negative runs).
- A CUDA wheel and ROCm wheel may both expose `torch.cuda`; the wrong backend or driver must still fail (Task 2 smoke assertions and Task 3 negative runs).
- Coverage and mutation invoke CTest separately; neither may accidentally discover GPU-only cases (Task 1 default discovery check).

## Task 1: Backend selection

**Files:** `pyproject.toml`, `python/tests/conftest.py`, GPU tests under `python/tests/`, `cmake/KashiNativeTests.cmake`, `scripts/test_cpp.py`.

**Interface:** `KASHI_TEST_BACKEND=cpu|cuda|rocm` (default `cpu`); exact `cuda` and `rocm` pytest markers and Catch2 tags. CMake cache setting `KASHI_TEST_BACKEND` receives the same value from `scripts/test_cpp.py`; CPU is also CMake's default so mutation retains CPU discovery.

- [ ] Add temporary cases named `cpu_only`, `cuda_only`, `rocm_only`, `either_gpu` to both test runners. Assert the exact collected name sets: CPU `{cpu_only}`, CUDA `{cuda_only, either_gpu}`, ROCm `{rocm_only, either_gpu}`. Run each collection before wiring selection; expect failure.
- [ ] Register markers in `[tool.pytest.ini_options]` (strict markers already enabled). In `pytest_collection_modifyitems(config, items)`, deselect by marker presence and notify `pytest_deselected`; reject invalid backend values as usage errors. Preserve user `-m` as a further restriction. Annotate existing GPU execution cases, not GPU artifact or fake-device cases; inspect CUDA assumptions before using both tags.
- [ ] In `KashiNativeTests.cmake`, use `catch_discover_tests(... TEST_SPEC ...)` with `~[cuda]~[rocm]`, `[cuda]`, or `[rocm]`. Validate the cache setting. Forward it explicitly in `scripts/test_cpp.py`; keep `--no-tests=error`, including the GPU empty-source branch. Preserve the CPU coverage and mutation invocations.
- [ ] Rerun the three pytest collections and three `ctest --show-only=json-v1` collections, including default coverage and mutation configuration. Assert an existing CUDA compiler-only case remains collected on CPU. Remove temporary cases, then repeat collection with the smoke cases once Task 2 lands.

## Task 2: Prove executable Kashi smoke paths

**Files:** Create `python/tests/test_pantheonsim_smoke.py`, `cpp/tests/pantheonsim_smoke.cpp`; use `cpp/include/kashi/iree_compiler.h`, `python/src/kashi/iree_backend.py`, `cmake/KashiNativeTests.cmake` as integration points.

**Interface:** pytest `test_kashi_gpu_smoke` and Catch2 `Kashi GPU smoke`, tagged per demonstrated backend. A selected smoke test asserts backend availability, dispatch and exact output; it never skips.

- [ ] Resolve a published CUDA 13 PantheonSim digest. Inspect the image's supported profiles and shim sonames; verify `vgpu run` propagates its library path through the active Python environment and CTest subprocesses. Try the locked CUDA and ROCm environments first. Record loader/version failures separately from missing Kashi backend support. If needed, pin a CI-only environment using the smallest real Kashi dependency set; do not modify `pixi.lock` or add soname aliases.
- [ ] For CUDA, compile `-relu(x)` with `compile_iree_fx(..., cuda_target="sm_80")`, assert nonempty PTX, and verify `[-2, 3]` produces `[0, -3]` on H100. Preload the simulator's shared `libcudart.so.13` for the pinned CUDA wheel. For native, compile a Torch MLIR fixture through `kashi::compileIree` and run the resulting `segment_0` with `iree-run-module --device=cuda`, verifying the expected output. Both focused cases must fail without a CUDA device/shim.
- [ ] For ROCm, first validate pinned IREE HIP compilation/loading and `gfx942` dispatch inside PantheonSim with the locked dependencies or a pinned CI-only stack. An upstream probe is diagnostic only. Apply the feasibility gate above before adding ROCm annotations to Kashi smoke cases. Once an actual Kashi HIP path exists, repeat the same known-output, artifact/device and missing-shim checks with a HIP driver and an explicit ROCm wheel check.

## Task 3: Wire PR CI

**Files:** `.github/workflows/test.yml`, new `.github/pantheonsim/Dockerfile` if a separate build/runtime base is needed.

**Interface:** Independent Linux job `PantheonSim CUDA (H100)`. The equivalent `PantheonSim ROCm (MI300X)` job is gated on the separate Kashi ROCm backend PR and successful Kashi HIP smokes. Set `KASHI_TEST_BACKEND` and `VGPU_GPU` explicitly; select the locked backend-specific Pixi platform.

- [ ] Pull the validated pinned image, or copy `/opt/pantheonsim` from it to a pinned Ubuntu 24.04-compatible toolchain stage. Build outside `vgpu run`; run Python and C++ selections inside it. Do not pass device nodes or runner tokens into the container. Keep existing CPU jobs unchanged.
- [ ] In each backend's job, run the exact Python and C++ smoke cases before the broader tagged selection. Require the exact smoke cases to pass: pytest reports a passed smoke case (an all-skipped report is fatal), and the native test must be discovered and assert the result. Include the profile, available device and resolved library paths in failure diagnostics.
- [ ] Validate an empty selector, deliberately skipped Python smoke, and wrong backend in a throwaway run; each must exit nonzero. Run the same Docker commands as the workflow for each supported lane on a CPU-only host. Validate the workflow with actionlint and run the focused CPU collection, native and coverage checks affected by selection. Do not make a lane required until both runner smokes are observed passing on that backend.
