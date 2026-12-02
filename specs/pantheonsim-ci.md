# PantheonSim GPU tests in CI

## Goal

Run small GPU execution tests on CPU-hosted Linux pull-request runners using the published PantheonSim Docker image. Cover CUDA and ROCm from Python and C++. Preserve existing CPU coverage and keep GPU compiler-only tests on CPU. Simulation checks correctness, not performance or hardware parity.

## Approach

Use a separate CUDA/ROCm matrix and the existing pytest and Catch2 runners. A single mixed GPU job would obscure backend-specific failures and loader configuration. A separate simulator-only test harness would duplicate selection and make tests harder to run on real hardware. Use the same backend annotations locally and in CI.

## Test selection

| Runs on | pytest | Catch2 |
| --- | --- | --- |
| CPU | No `cuda` or `rocm` marker | No `[cuda]` or `[rocm]` tag |
| CUDA | `@pytest.mark.cuda` | `[cuda]` |
| ROCm | `@pytest.mark.rocm` | `[rocm]` |
| Either GPU backend | Both decorators | `[cuda][rocm]` |

Register Python markers and use strict marker validation. CPU test and coverage entry points exclude both GPU annotations; each GPU job selects only its backend. Both annotations mean run once per backend, not require both devices in one process. Pass the selected backend explicitly to test helpers; do not infer ROCm vs. CUDA from `torch.cuda.is_available()`, which HIP builds also expose. Do not blanket-tag tests that only compile or inspect GPU artifacts.

Both runners use `KASHI_TEST_BACKEND=cpu|cuda|rocm` (default `cpu`). For example, on a CUDA machine run `KASHI_TEST_BACKEND=cuda pixi run test-python` or `KASHI_TEST_BACKEND=cuda pixi run test-cpp`. Python hardware tests that may skip use the `require_cuda` fixture; the CI smoke test asserts availability instead.

For GPU tests that also work in simulation, add `@pytest.mark.pantheonsim` or `[pantheonsim]` alongside the backend annotations. CI runs that subset; local GPU runs still include hardware-only tests. This keeps tests for CUDA graphs, vendor libraries and full models off the simulator unless they are known to work there.

## Container and CI contract

- Add a separate Linux GPU job to the PR test workflow. Run CUDA and ROCm separately with explicit profiles: `nvidia/h100` and `amd/mi300x`. H100 runs forward-compatible `sm_80` PTX because the pinned IREE compiler does not support `sm_90`; the ROCm compiler target is `gfx942`. No GPU devices or privileged container required. Enable CUDA first; enable the ROCm lane after the separate Kashi ROCm backend PR lands and both ROCm smoke tests pass.
- Pin a published PantheonSim image by digest. It contains runtime shims but no `nvcc` or `hipcc`. If build tools or a newer userspace are needed, copy `/opt/pantheonsim` from that image into a pinned compatible build/runtime image using the [upstream Docker pattern](https://github.com/pantheongpu/pantheonsim/blob/main/docs/docker.md). Start the test process and its children with `vgpu run`; validate that it loads the shims rather than real drivers or CPU fallbacks. Any CUDA runtime linked by the smoke tests must be shared, not static.
- Validate actual library and loader compatibility before making either lane a required check. The project pins CUDA 13 and ROCm 10 Python environments; upstream documents CUDA 13.0 and ROCm 6.4/7.x shim sonames, not ROCm 10. First try the existing locked dependencies. If incompatible, establish a separate pinned test environment that can exercise Kashi through its real GPU execution path; do not downgrade production locks, invent soname aliases, or substitute a standalone simulator probe for Kashi coverage. If no such combination is demonstrated, report the incompatible dependency and leave that lane non-required pending a design decision.
- Bootstrap verification must exercise a tiny deterministic Kashi GPU computation through each test runner on each backend and assert known output. A discovery probe alone is not sufficient. Keep real-hardware tests and benchmarks out of this initial scope.

## Acceptance

1. CPU pytest and Catch2 selections include unmarked tests and exclude all three GPU annotation combinations. CUDA and ROCm selections each run their own and dual-tagged tests, never the opposite-only or unmarked tests.
2. Each simulator lane proves the intended backend is loaded and executes at least one Python and one C++ GPU smoke test. Missing shim/device, zero selected tests, an all-skipped GPU smoke suite, or incorrect output fails the lane.
3. Existing CPU workflow, coverage reporting and production lock behavior remain intact. Publish separate CUDA and ROCm check results with runtime diagnostics on failure.
