#!/usr/bin/env bash
set -euo pipefail

if [[ ${1-} == --rocm || ${CONDA_OVERRIDE_AMDGPU+x} ]]; then
    echo 'ROCm simulation is unavailable: waiting for a PantheonSim release with HIPK support.' >&2
    exit 1
fi

# Docker image names must be lowercase; macOS uuidgen prints uppercase.
name="kashi-pantheonsim-$( (uuidgen 2>/dev/null || printf '%s-%s-%s' "$$" "$RANDOM" "$RANDOM") |
    tr '[:upper:]' '[:lower:]')"
cleanup() {
    docker rm -f "$name" >/dev/null 2>&1 || true
    docker image rm "$name" >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

printf 'Preparing cached CUDA dependencies with BuildKit...\n' >&2
tar -cf - pyproject.toml pixi.lock scripts/pantheonsim.Dockerfile | \
    docker buildx build --platform linux/amd64 --load --tag "$name" \
        --file scripts/pantheonsim.Dockerfile -
# Docker attach otherwise gives Pixi a pipe, disabling its progress display.
# The CUDA test fixtures on main probe the supported IREE target.
docker create --tty --name "$name" --platform linux/amd64 \
    --mount "type=bind,source=$PWD,target=/checkout,readonly" \
    --workdir /workspace --entrypoint bash \
    -e VGPU_GPU=nvidia/h100 -e CONDA_OVERRIDE_CUDA=13.0 \
    -e CONDA_OVERRIDE_CUDA_ARCH=9.0 -e CMAKE_GENERATOR=Ninja \
    -e VGPU_MEMORY_RAM_MB=4096 -e KASHI_TEST_QWEN38_TRITON=1 \
    -e FLASHINFER_USE_CUDA_NORM=1 \
    -e CMAKE_LINKER_TYPE=MOLD -e SCCACHE_GHA_ENABLED=false \
    "$name" -euo pipefail -c '
        tar -C /checkout --exclude=./.git --exclude=./.pixi --exclude=./build \
            --exclude=.pytest_cache --exclude=__pycache__ -cf - . | tar -xf -
        printf "Installing Kashi from the current checkout...\n" >&2
        pixi install --locked --platform linux-64-cuda
        # Match the CUDA CI loader and JIT toolchain. Keep the nvcc shim first.
        export PATH="/opt/pantheonsim/bin:$PATH:/usr/local/cuda-13.0/bin"
        export CPATH="/usr/local/cuda-13.0/include${CPATH:+:$CPATH}"
        export LIBRARY_PATH="$VGPU_SHIM_DIR${LIBRARY_PATH:+:$LIBRARY_PATH}"
        VGPU_MEMORY_DIR=$(mktemp -d /tmp/pantheonsim-memory.XXXXXX)
        export VGPU_MEMORY_DIR
        printf "Running CUDA pytest on the simulated H100...\n" >&2
        status=0
        pixi run --locked --no-install --platform linux-64-cuda vgpu run --preload \
            env -u TRITON_PTXAS_PATH python -u -X faulthandler -m pytest -m cuda "$@" || status=$?
        if (( status != 0 )); then
            find /tmp -type f -name iree-compile.log -print -exec cat {} + || true
        fi
        exit "$status"
    ' bash "$@" >/dev/null

docker start --attach "$name" &
wait "$!"
