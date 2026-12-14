# syntax=docker/dockerfile:1
FROM ghcr.io/pantheongpu/pantheonsim@sha256:6fc89030484d0fd102cdea1a78fdb79e7421684b744f11b17c10b4e1dec50fc4
ENV PATH="/root/.pixi/bin:${PATH}" \
    CONDA_OVERRIDE_CUDA=13.0 CONDA_OVERRIDE_CUDA_ARCH=9.0 \
    PIXI_NO_TELEMETRY=1
RUN apt-get update -qq && apt-get install -y --no-install-recommends ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSLo /tmp/install-pixi.sh https://pixi.sh/install.sh \
    && PIXI_VERSION=v0.86.0 bash /tmp/install-pixi.sh && rm /tmp/install-pixi.sh
WORKDIR /workspace
COPY pyproject.toml pixi.lock ./
RUN --mount=type=cache,target=/root/.cache/rattler/cache,sharing=locked \
    PIXI_CACHE_DIR=/root/.cache/rattler/cache pixi install --locked --platform linux-64-cuda --skip kashi
RUN curl --fail --silent --show-error --location --retry 3 \
      https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
      --output /tmp/cuda-keyring.deb \
    && dpkg -i /tmp/cuda-keyring.deb && rm /tmp/cuda-keyring.deb \
    && apt-get update -qq && apt-get install -y --no-install-recommends \
      cuda-nvcc-13-0 cuda-nvrtc-dev-13-0 libcublas-dev-13-0 libcurand-dev-13-0 \
    && rm -rf /var/lib/apt/lists/*
