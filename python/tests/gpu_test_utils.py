"""Mark GPU tests and select visible devices for in-process vLLM tests."""

import math
import sys
from functools import cache

import pytest
import torch

_cuda_device_required = pytest.mark.skipif(
    not torch.version.cuda or not torch.cuda.is_available(),
    reason="CUDA device required",
)
skip_cuda_on_rocm = pytest.mark.skipif(
    bool(torch.version.hip), reason="CUDA is not available in ROCm builds"
)
skip_iree_gpu_on_macos = pytest.mark.skipif(
    sys.platform == "darwin", reason="IREE GPU backends are not exercised on macOS"
)


def cuda_gpu_required(test):
    """Select a PyTorch CUDA test and skip it without a CUDA device."""
    return pytest.mark.cuda(_cuda_device_required(test))


def cuda_codegen_only(test):
    """Select CUDA compilation without a GPU, skipping on macOS and ROCm builds."""
    test = skip_cuda_on_rocm(skip_iree_gpu_on_macos(test))
    return pytest.mark.cuda(pytest.mark.cuda_codegen_only(test))


@cache
def probe_cuda_target(capability):
    """Find the highest PTX target IREE can compile for this capability."""
    from iree.compiler import compile_str
    from iree.compiler.tools.binaries import CompilerToolError

    major, minor = capability
    for sm in range(major * 10 + minor, 59, -1):
        target = f"sm_{sm}"
        try:
            compile_str(
                "func.func @add(%x: tensor<32xf32>) -> tensor<32xf32> {"
                " %y = arith.addf %x, %x : tensor<32xf32>"
                " return %y : tensor<32xf32> }",
                input_type="none",
                extra_args=[
                    "--iree-hal-target-device=cuda",
                    f"--iree-cuda-target={target}",
                    "--iree-cuda-use-ptxas=false",
                ],
            )
        except CompilerToolError as error:
            diagnostic = str(error)
            if (
                "missing GPU target" not in diagnostic
                and "Unknown CUDA target" not in diagnostic
            ):
                raise
        else:
            return target
    raise RuntimeError(f"IREE has no PTX target for CUDA capability {capability}")


# vLLM validates this fraction of total memory at startup even when the KV
# cache has an explicit size. Reserve headroom for its NCCL and cuBLAS setup.
GPU_MEMORY_UTILIZATION = 0.8
_INITIALIZATION_HEADROOM = 256 * 1024**2


def _fits(free, total, major, min_free_bytes, min_cuda_major, utilization):
    """Check both the model's needs and vLLM's startup memory reservation."""
    required = max(
        min_free_bytes, math.ceil(total * utilization) + _INITIALIZATION_HEADROOM
    )
    return free >= required and major >= min_cuda_major


def select_gpu(
    *,
    min_free_bytes,
    min_cuda_major=0,
    min_gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
    preferred_free_bytes=0,
    preferred_cuda_major=0,
):
    """Return a visible GPU ordinal suitable for in-process vLLM execution.

    Devices able to run the preferred large model rank first, then devices
    meeting the usual vLLM budget, then available memory. This lets a single
    process retain the same device without unnecessarily skipping larger tests.
    Skips if no visible device meets the minimum requirements.
    """
    if not (torch.version.cuda or torch.version.hip) or not torch.cuda.is_available():
        pytest.skip("an available CUDA or ROCm device is required")
    candidates = []
    for index in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(index)
        major = (
            torch.cuda.get_device_properties(index).major if torch.version.cuda else 0
        )
        if not _fits(
            free,
            total,
            major,
            min_free_bytes,
            min_cuda_major,
            min_gpu_memory_utilization,
        ):
            continue
        preferred = _fits(
            free,
            total,
            major,
            preferred_free_bytes,
            preferred_cuda_major,
            GPU_MEMORY_UTILIZATION,
        )
        standard = _fits(free, total, major, 1024**3, 0, GPU_MEMORY_UTILIZATION)
        candidates.append((preferred, standard, free, index))
    if not candidates:
        pytest.skip(
            "no visible GPU has enough free memory for the model and vLLM budget"
        )
    # torch ordinals already respect CUDA_VISIBLE_DEVICES, including MIG masks;
    # vLLM interprets integer device_ids relative to that same visible set.
    return max(candidates, key=lambda candidate: candidate[:3])[3]


def require_gpu(device, *, min_free_bytes, min_cuda_major=0):
    """Skip if the session-selected device can no longer run this model."""
    if device is None:
        pytest.skip("an available CUDA or ROCm device is required")
    free, total = torch.cuda.mem_get_info(device)
    major = torch.cuda.get_device_properties(device).major if torch.version.cuda else 0
    if not _fits(
        free, total, major, min_free_bytes, min_cuda_major, GPU_MEMORY_UTILIZATION
    ):
        pytest.skip("selected GPU lacks memory or compute capability for the model")
