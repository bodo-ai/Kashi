"""Register the runtime op emitted by the native residual/FP8 quantization pass."""

import torch


@torch.library.custom_op(
    "kashi::residual_rms_fp8_quant", mutates_args=(), device_types="cuda"
)
def _fused(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, epsilon: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Produce row-major group-128 FP8 activations and the rounded residual."""
    from kashi._residual_fp8_kernel import launch

    return launch(x, residual, weight, epsilon)


@_fused.register_fake
def _fake(x, residual, weight, epsilon):
    return (
        torch.empty_like(x, dtype=torch.float8_e4m3fnuz),
        x.new_empty((x.shape[0], x.shape[1] // 128), dtype=torch.float32),
        torch.empty_like(residual),
    )
