"""ROCm kernel for the Qwen residual/normalization FP8 epilogue."""

import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(
    x,
    residual,
    weight,
    quant,
    scales,
    residual_out,
    eps: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
):
    # One program owns one dense token row; the RMS reduction spans all groups.
    row = tl.program_id(0)
    col = tl.arange(0, block)
    valid = col < width
    offset = row * width + col
    summed = tl.load(x + offset, valid, 0).to(tl.float32) + tl.load(
        residual + offset, valid, 0
    ).to(tl.float32)
    tl.store(residual_out + offset, summed.to(tl.bfloat16), valid)
    inv_rms = tl.rsqrt(tl.sum(summed * summed, 0) / width + eps)
    gamma = 1.0 + tl.load(weight + col, valid, 0).to(tl.float32)
    # Match the BF16 boundary of the standalone AITER quantizer.
    normalized = ((summed * inv_rms) * gamma).to(tl.bfloat16).to(tl.float32)
    groups = tl.reshape(normalized, (block // 128, 128))
    maximum = tl.max(tl.abs(groups), 1)
    scale = tl.maximum(maximum, 1.0e-10) / 240.0
    values = tl.clamp(groups / scale[:, None], -240.0, 240.0)
    tl.store(quant + offset, tl.reshape(values, (block,)).to(tl.float8e4b8), valid)
    # CK consumes one row-major FP32 scale for each group of 128 channels.
    group = tl.arange(0, block // 128)
    tl.store(scales + row * (width // 128) + group, scale, group < width // 128)


def launch(x, residual, weight, epsilon):
    """Normalize and quantize dense BF16 rows with a group-aligned width.

    ``weight`` stores zero-centered BF16 RMSNorm weights; ``epsilon`` stabilizes
    the FP32 RMS reduction. Return FP8 values, row-major FP32 group scales, and
    the BF16 residual sum as fresh tensors.
    """
    rows, width = x.shape
    values = torch.empty_like(x, dtype=torch.float8_e4m3fnuz)
    scales = torch.empty((rows, width // 128), dtype=torch.float32, device=x.device)
    residual_out = torch.empty_like(x)
    if rows:
        block = triton.next_power_of_2(width)
        _kernel[(rows,)](
            x,
            residual,
            weight,
            values,
            scales,
            residual_out,
            epsilon,
            width,
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return values, scales, residual_out
