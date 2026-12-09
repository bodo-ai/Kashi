# Run PantheonSim CUDA tests through Pixi

## Goal

After #43, let contributors run Kashi’s CUDA Python tests on a simulated H100 from Linux or macOS, including Apple silicon, without a physical GPU or a PantheonSim source build. The host needs Pixi and a running Docker engine capable of running `linux/amd64` containers.

## Design

- `pixi run --locked --no-install test-pantheonsim` launches a disposable `linux/amd64` container from the digest-pinned PantheonSim CUDA image used by #43. The host flag skips installing Kashi into the host Pixi environment. Install the locked `linux-64-cuda` Pixi environment inside the container instead. On Apple silicon, Docker runs the image through x86-64 emulation.
- Use BuildKit to cache Pixi bootstrap and locked third-party CUDA dependencies separately from Kashi source. Build and test the current checkout in the disposable container. Remove the temporary image tag during cleanup; leave reclaimable BuildKit cache records. Use Docker's configured age and disk-usage policies rather than promising a fixed TTL or changing daemon settings.
- Run the current checkout, including uncommitted source edits, without copying or overwriting host build outputs. Mount source read-only and stage it in a container-local workspace, excluding host `.pixi`, build outputs, and test caches. Remove the container and its workspace after success, failure, or Ctrl-C. Keep the downloaded Docker image in Docker’s normal cache; do not prune Docker state.
- Inside the container, run pytest through `vgpu run` on `nvidia/h100` with #43’s CUDA runtime preload. Default to the `cuda` marker, forward argument tokens unchanged (including quoted expressions and node IDs), and propagate pytest’s exit status. For example: `pixi run --locked --no-install test-pantheonsim -k 'sigmoid and not parity'`. Do not fall back to CPU or physical GPU execution.
- An explicit `test-pantheonsim --rocm` request, or a host with `CONDA_OVERRIDE_AMDGPU` set for ROCm, exits nonzero before touching Docker: `ROCm simulation is unavailable: waiting for a PantheonSim release with HIPK support.` Leave #43’s CI jobs and coverage unchanged, including the patched ROCm simulator build. Native tests are out of scope.

## Alternatives

Installing the prebuilt simulator into Pixi avoids a container on Linux but cannot run the Linux simulator directly on macOS. Running #43’s prebuilt image through Docker adds an emulation requirement on Apple silicon but keeps one runner and leaves the host environment untouched.

A named volume would also avoid repeat downloads, but Docker does not automatically expire unused volumes. BuildKit provides Docker-managed reclamation without a persistent runner volume.

## Acceptance

- Before opening the PR, run a focused CUDA execution test on Linux x86-64 with Docker and no physical GPU. Confirm the test executes rather than skips, a node ID and a quoted `-k` expression narrow selection correctly, and an invalid pytest invocation returns its nonzero exit status. Apple silicon remains a supported target; a coworker will verify it during PR review.
- Confirm successful, failed, and interrupted runs leave no runner container, temporary image tag, or generated checkout files behind. Confirm a warm run reuses the locked dependency layer and picks up source edits without downloading dependencies again.
- On the ROCm Pixi platform, confirm the task exits nonzero with the specified message before invoking Docker.
