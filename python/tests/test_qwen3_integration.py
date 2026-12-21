"""Exercise real Qwen3 prefill and decode through the kashi vLLM backend."""

from functools import partial

import backend_spy
import gpu_test_utils
import pytest
from backend_spy import VLLM_BACKEND, VLLM_MODE, VLLM_SPY
from kashi.iree_backend import compile_iree_backend
from vllm_test_utils import (
    QWEN_MAX_TOKENS,
    QWEN_PROMPTS,
    assert_outputs_match,
    generate_qwen,
)

pytestmark = [pytest.mark.integration]
if VLLM_MODE == "cuda":
    pytestmark.append(pytest.mark.cuda)
elif VLLM_MODE == "hip":
    pytestmark.append(pytest.mark.rocm)


@pytest.mark.parametrize("decompose", [False, True], ids=["custom-ops", "decomposed"])
def test_qwen3_generation_matches_uncompiled_vllm(
    request, monkeypatch, vllm_device, decompose
):
    """Bound compiled Qwen3 full-vocabulary error on identical eager prefixes."""
    if VLLM_MODE != "native":
        gpu_test_utils.require_gpu(vllm_device, min_free_bytes=1024**3)
    elif decompose:
        pytest.skip("decomposed Qwen3 parity requires CUDA or ROCm")

    qwen_model_dir = request.getfixturevalue("qwen_model_dir")
    monkeypatch.setattr(
        backend_spy,
        "compile_iree_backend",
        partial(compile_iree_backend, decompose_custom_ops=decompose),
    )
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

    ((_, fn),) = VLLM_SPY.calls
    if decompose:
        partitioned = (fn.compilation.artifact_dir / "partitioned.mlir").read_text()
        assert "kashi.decomposed:_C.rms_norm#0" in partitioned
        assert "kashi.decomposed:_C.silu_and_mul#0" in partitioned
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
