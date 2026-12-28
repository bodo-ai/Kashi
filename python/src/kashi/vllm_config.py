"""Configure vLLM's existing FP8 GEMM backends without changing Kashi kernels."""

import os
from typing import Literal


def configure_fp8_gemm(
    backend: Literal["auto", "triton", "aiter"],
    *,
    additional_config: dict[str, object] | None = None,
) -> dict[str, dict[str, object]]:
    """Select Qwen's block-scaled FP8 linear backend before importing vLLM.

    Args:
        backend: ``auto`` preserves vLLM selection; ``triton`` and ``aiter``
            override block-scaled FP8 linear layers. AITER is ROCm-only and
            vLLM rejects it on unsupported platforms.
        additional_config: Existing vLLM options, whose explicit GDN prefill
            selection is preserved.

    Returns:
        Keyword options for vLLM, including ``kernel_config``. AITER enables
        its master/linear flags, defaults independently controlled non-GEMM
        features off, and defaults GDN prefill to Triton. Explicit feature and
        diagnostics settings are preserved. The locked vLLM version also
        enables AITER GDN decode through the master flag; it has no separate
        decode selector. Its linear flag also enables automatic AITER selection
        for other supported quantization schemes without an explicit backend.

    Raises:
        ValueError: If the requested backend is unsupported.
    """
    if backend not in ("auto", "triton", "aiter"):
        raise ValueError(f"Unsupported FP8 GEMM backend: {backend!r}")
    options = {}
    if additional_config is not None:
        options["additional_config"] = additional_config
    if backend == "auto":
        return options
    if backend == "aiter":
        os.environ["VLLM_ROCM_USE_AITER"] = "1"
        os.environ["VLLM_ROCM_USE_AITER_LINEAR"] = "1"
        # The master flag otherwise redirects attention and opaque RMSNorm too.
        for name in (
            "VLLM_ROCM_USE_AITER_RMSNORM",
            "VLLM_ROCM_USE_AITER_MHA",
            "VLLM_ROCM_USE_AITER_MLA",
            "VLLM_ROCM_USE_AITER_MOE",
            "VLLM_ROCM_USE_AITER_CUSTOM_AR",
            "VLLM_ROCM_USE_AITER_TRITON_GEMM",
        ):
            os.environ.setdefault(name, "0")
        os.environ.setdefault("AITER_LOG_TUNED_CONFIG", "1")
        options["additional_config"] = {
            "gdn_prefill_backend": "triton",
            **(additional_config or {}),
        }
    options["kernel_config"] = {"linear_backend_per_quant": {"fp8_block_w8a8": backend}}
    return options
