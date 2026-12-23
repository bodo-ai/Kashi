# syntax=docker/dockerfile:1
# CUDA stays on 0.2.1 because 0.2.2 aborts the FP8 model tests.
ARG PANTHEONSIM_IMAGE=ghcr.io/pantheongpu/pantheonsim@sha256:6fc89030484d0fd102cdea1a78fdb79e7421684b744f11b17c10b4e1dec50fc4
FROM ${PANTHEONSIM_IMAGE}
ARG PIXI_PLATFORM=linux-64-cuda
ENV PATH="/root/.pixi/bin:${PATH}" \
    PIXI_NO_TELEMETRY=1 \
    PIXI_CACHE_DIR=/checkout/.pixi/cache
RUN apt-get update -qq && apt-get install -y --no-install-recommends ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSLo /tmp/install-pixi.sh https://pixi.sh/install.sh \
    && PIXI_VERSION=v0.86.0 bash /tmp/install-pixi.sh && rm /tmp/install-pixi.sh
WORKDIR /checkout
RUN set -eu; \
    if [ "$PIXI_PLATFORM" = linux-64-cuda ]; then \
        curl --fail --silent --show-error --location --retry 3 \
            https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
            --output /tmp/cuda-keyring.deb; \
        dpkg -i /tmp/cuda-keyring.deb; \
        rm /tmp/cuda-keyring.deb; \
        apt-get update -qq; \
        apt-get install -y --no-install-recommends \
            cuda-nvcc-13-0 cuda-nvrtc-dev-13-0 libcublas-dev-13-0 libcurand-dev-13-0; \
        rm -rf /var/lib/apt/lists/*; \
    else \
        apt-get update -qq; \
        apt-get install -y --no-install-recommends g++; \
        rm -rf /var/lib/apt/lists/*; \
        src=https://raw.githubusercontent.com/pantheongpu/pantheonsim/efbcca2590ed62c4b4741ff1395ab673102265bd; \
        dir=$(mktemp -d); \
        trap 'rm -rf "$dir"' EXIT; \
        mkdir "$dir/vgpu"; \
        curl --fail --silent --show-error --location --retry 3 \
            "$src/amd/include/vgpu/hsa_abi.h" --output "$dir/vgpu/hsa_abi.h"; \
        curl --fail --silent --show-error --location --retry 3 \
            "$src/amd/src/rocminfo.cpp" --output "$dir/rocminfo.cpp"; \
        g++ -std=c++17 -I"$dir" "$dir/rocminfo.cpp" -L"$VGPU_SHIM_DIR" -lhsa-runtime64 \
            -o "${VGPU_SHIM_DIR%/*}/vgpu-rocminfo"; \
    fi
