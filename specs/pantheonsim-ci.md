# PantheonSim GPU tests in CI

## Goal

Run small GPU execution tests on CPU-hosted Linux pull-request runners using PantheonSim. Cover CUDA and ROCm from Python and C++. Preserve existing CPU coverage and keep GPU compiler-only tests on CPU. Simulation checks correctness, not performance or hardware parity.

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

- Both GPU jobs build PantheonSim from pinned source on CPU-hosted Linux runners instead of using the published Docker image.
- Existing CPU test, coverage, and mutation jobs keep their CPU selections. Production dependency locks remain unchanged.
- Combine Linux CPU, H100, and MI300X Python line and branch coverage before applying the changed-line gate. Include GPU execution code in the gate; use the Linux native report for C++.
