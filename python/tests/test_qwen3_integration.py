"""Exercise real Qwen3 prefill and decode through the kashi vLLM backend."""

import gpu_test_utils
import pytest
from backend_spy import VLLM_BACKEND, VLLM_SPY
from vllm_test_utils import (
    QWEN_MAX_TOKENS,
    QWEN_PROMPTS,
    assert_outputs_match,
    generate_qwen,
)

pytestmark = pytest.mark.integration


def test_qwen3_generation_matches_uncompiled_vllm(qwen_model_dir, vllm_device):
    """Bound compiled Qwen3 full-vocabulary error on identical eager prefixes."""
    if vllm_device is not None:
        gpu_test_utils.require_gpu(vllm_device, min_free_bytes=1024**3)

    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    compiled = generate_qwen(
        qwen_model_dir,
        CompilationConfig(
            mode=CompilationMode.DYNAMO_TRACE_ONCE,
            backend=VLLM_BACKEND,
            # Replaying a CUDA graph would bypass the Python spy on decode.
            cudagraph_mode=CUDAGraphMode.NONE,
        ),
        record_generation=True,
        gpu_device=vllm_device,
    )
    reference = generate_qwen(
        qwen_model_dir,
        CompilationConfig(
            mode=CompilationMode.NONE,
            cudagraph_mode=CUDAGraphMode.NONE,
        ),
        gpu_device=vllm_device,
    )

    assert len(VLLM_SPY.calls) == 1
    gm, rebuilt = VLLM_SPY.calls[0]
    assert rebuilt is not gm.forward
    # Both prompts are prefilled in one batch; subsequent calls decode both.
    assert {14, 2} <= set(VLLM_SPY.token_counts)

    assert_outputs_match(
        compiled,
        reference,
        num_prompts=len(QWEN_PROMPTS),
        max_tokens=QWEN_MAX_TOKENS,
        rtol=1e-4,
        atol=1e-5,
    )
