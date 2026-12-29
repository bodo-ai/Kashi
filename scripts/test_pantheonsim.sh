#!/usr/bin/env bash
set -euo pipefail

platform=linux-64-cuda
if [[ ${1-} == --rocm ]]; then
    platform=linux-64-rocm
    shift
elif [[ ${CONDA_OVERRIDE_AMDGPU+x} ]]; then
    platform=linux-64-rocm
fi

if [[ $platform == linux-64-rocm ]]; then
    backend=ROCm
    image=ghcr.io/pantheongpu/pantheonsim@sha256:7e18765c3717163f0cf1ff12b0e68485ca27ad87532e0b6fe79ea365db7c86c3
    gpu_env=(-e VGPU_GPU=amd/mi300x -e "CONDA_OVERRIDE_AMDGPU=${CONDA_OVERRIDE_AMDGPU:-0}"
        -e KASHI_ENABLE_ROCM=1 -e KASHI_DISABLE_CUDA=1)
else
    backend=CUDA
    image=ghcr.io/pantheongpu/pantheonsim@sha256:6fc89030484d0fd102cdea1a78fdb79e7421684b744f11b17c10b4e1dec50fc4
    gpu_env=(-e VGPU_GPU=nvidia/h100 -e CONDA_OVERRIDE_CUDA=13.0
        -e CONDA_OVERRIDE_CUDA_ARCH=9.0 -e KASHI_TEST_QWEN38_TRITON=1
        -e FLASHINFER_USE_CUDA_NORM=1)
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

# Keep the large locked wheels outside Docker's much smaller storage filesystem.
cache="$PWD/build/pantheonsim/$platform"
# Docker cannot create nested mount points after mounting the checkout read-only.
mkdir -p "$PWD/.pixi" "$cache/pixi" "$cache/build"
printf 'Preparing the %s simulator toolchain...\n' "$backend" >&2
tar -cf - scripts/pantheonsim.Dockerfile | \
    docker buildx build --platform linux/amd64 --load --tag "$name" \
        --build-arg "PIXI_PLATFORM=$platform" --build-arg "PANTHEONSIM_IMAGE=$image" \
        --file scripts/pantheonsim.Dockerfile -
# Docker attach otherwise gives Pixi a pipe, disabling its progress display.
docker create --tty --name "$name" --platform linux/amd64 \
    --mount "type=bind,source=$PWD,target=/checkout,readonly" \
    --mount "type=bind,source=$cache/pixi,target=/checkout/.pixi" \
    --mount "type=bind,source=$cache/build,target=/checkout/build" \
    --workdir /checkout --entrypoint bash \
    "${gpu_env[@]}" -e "PIXI_PLATFORM=$platform" -e CMAKE_GENERATOR=Ninja \
    -e VGPU_MEMORY_RAM_MB=4096 \
    -e "PYTEST_ADDOPTS=-o cache_dir=/checkout/build/pytest-cache" \
    -e CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}" \
    -e CMAKE_LINKER_TYPE=MOLD -e SCCACHE_GHA_ENABLED=false \
    "$name" -euo pipefail -c '
        printf "Installing Kashi from the current checkout...\n" >&2
        pixi install --locked --platform "$PIXI_PLATFORM"
        # Keep model weights from exhausting host RAM on either simulator backend.
        export VGPU_MEMORY_DIR
        VGPU_MEMORY_DIR=$(mktemp -d /tmp/pantheonsim-memory.XXXXXX)
        status=0
        if [[ $PIXI_PLATFORM == linux-64-rocm ]]; then
            printf "Running ROCm pytest on the simulated MI300X...\n" >&2
            pixi run --locked --no-install --platform "$PIXI_PLATFORM" vgpu run \
                python -u .github/scripts/test-rocm-python.py -m rocm "$@" || status=$?
        else
            # Match the CUDA CI loader and JIT toolchain. Keep the nvcc shim first.
            export PATH="/opt/pantheonsim/bin:$PATH:/usr/local/cuda-13.0/bin"
            export CPATH="/usr/local/cuda-13.0/include${CPATH:+:$CPATH}"
            export LIBRARY_PATH="$VGPU_SHIM_DIR${LIBRARY_PATH:+:$LIBRARY_PATH}"
            printf "Running CUDA pytest on the simulated H100...\n" >&2
            pixi run --locked --no-install --platform "$PIXI_PLATFORM" vgpu run --preload \
                env -u TRITON_PTXAS_PATH python -u -X faulthandler -m pytest -m cuda "$@" || status=$?
        fi
        if (( status != 0 )); then
            find /tmp -type f -name iree-compile.log -print -exec cat {} + || true
        fi
        exit "$status"
    ' bash "$@" >/dev/null

docker start --attach "$name" &
wait "$!"
