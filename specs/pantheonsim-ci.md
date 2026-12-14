# PantheonSim GPU tests in CI

## Goal

Run small CUDA and ROCm Python execution tests on CPU-hosted Linux pull-request runners using PantheonSim. Preserve existing CPU coverage and keep GPU compiler-only tests on CPU. Simulation checks correctness, not performance or hardware parity.

## Approach

Use the existing pytest and Catch2 runners and keep CUDA and ROCm in separate jobs so backend failures and loader configuration stay isolated. Run one fixed GPU model per backend (H100 for CUDA and MI300X for ROCm) rather than expanding CI across GPU models. Use the same backend annotations locally and in CI.

## Test selection

| Runs on | pytest | Catch2 |
| --- | --- | --- |
| CPU | No `cuda` or `rocm` marker | No `[cuda]` or `[rocm]` tag |
| CUDA | `@pytest.mark.cuda` | `[cuda]` |
| CPU and CUDA (compiler-only) | `@cuda_codegen_only` | — |
| ROCm | `@pytest.mark.rocm` | `[rocm]` |
| Either GPU backend | Both decorators | `[cuda][rocm]` |

Register Python markers and use strict marker validation. CPU test and coverage entry points exclude GPU execution but keep tests marked `cuda_codegen_only`. Use `python -m pytest -m cuda` to select both CUDA compilation and execution tests, `-m rocm` to select ROCm execution, and `ctest --test-dir build/test-cpp -L '^cuda$'` or `-L '^rocm$'` for a configured native build. A test with both backend annotations is selected on either backend. Use `@cuda_gpu_required` for tests that need a PyTorch CUDA device; it applies the `cuda` marker and skips when no CUDA device is available.

## Simulator and CI contract

- The H100 job uses the digest-pinned PantheonSim CUDA Docker image for CUDA launch and sigmoid parity tests. The MI300X job builds pinned PantheonSim source with HIPK support and uses locked ROCm PyTorch for sigmoid and direct HIP launch coverage. Both jobs use `vgpu run` without physical GPUs.
- The MI300X job uses the published ROCm IREE SDK and a checksum-pinned FlyDSL wheel with isolated MLIR bindings. In addition to smoke tests, it requires Qwen3.8 FP8 FX and IREE VMFB parity in FP32-accumulation mode; skips fail the parity step.
- Existing CPU test, coverage, and mutation jobs keep their CPU selections. Production dependency locks remain unchanged.
- Run each simulator suite only when the PR adds a test or parameter case marked for that backend. A newly applied backend marker counts as a new case for that backend.
- Combine Linux CPU Python line and branch coverage with reports from the simulators that ran before applying the changed-line gate. Include GPU execution code in the gate; use the Linux native report for C++.
