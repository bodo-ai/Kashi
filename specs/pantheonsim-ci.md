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

Register Python markers and use strict marker validation. CPU test and coverage entry points exclude both GPU annotations. Use `python -m pytest -m cuda` or `-m rocm` to select the backend, and `ctest --test-dir build/test-cpp -L '^cuda$'` or `-L '^rocm$'` for a configured native build. A test with both annotations is selected on either backend. Keep availability skips at the test and leave compiler-only tests unmarked.

## Container and CI contract

- Use separate Linux GitHub Actions jobs for H100 and MI300X with the same digest-pinned [PantheonSim image](https://github.com/pantheongpu/pantheonsim/blob/main/docs/docker.md). Do not pass GPU devices into the container.
- The H100 job runs CUDA cases in `python/tests/test_iree_cuda.py` using the simulator's shared CUDA runtime. The MI300X job runs ROCm cases in `python/tests/test_iree_sigmoid.py`: PyTorch constructs the FX graph on the host and IREE executes the Kashi-imported graph with the HIP driver. Both jobs launch through `vgpu run`.
- Existing CPU test, coverage, and mutation jobs keep their CPU selections. Production dependency locks remain unchanged.
- Combine Linux CPU, H100, and MI300X Python line and branch coverage before applying the changed-line gate. Include GPU execution code in the gate; use the Linux native report for C++.
