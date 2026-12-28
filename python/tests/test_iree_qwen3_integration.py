"""Compare executable IREE backends against real vLLM Qwen3 inference."""

import backend_spy
import gpu_test_utils
import pytest
import torch
from backend_spy import VLLM_BACKEND, VLLM_SPY
from vllm_test_utils import (
    QWEN_MAX_TOKENS,
    QWEN_PROMPTS,
    assert_outputs_match,
    generate_qwen,
)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("cuda", marks=pytest.mark.cuda),
        pytest.param("hip", marks=pytest.mark.rocm),
    ],
)
@pytest.mark.parametrize("decompose", [False, True], ids=["custom-ops", "decomposed"])
def test_iree_qwen3_matches_uncompiled_generation(
    request, tmp_path, monkeypatch, mode, decompose, vllm_device
):
    """Direct GPU execution preserves generation with and without decomposition."""
    matching_build = torch.version.hip if mode == "hip" else torch.version.cuda
    if not matching_build or not torch.cuda.is_available():
        pytest.skip(f"direct {mode} execution requires matching PyTorch and a GPU")
    gpu_test_utils.require_gpu(vllm_device, min_free_bytes=1024**3)

    if mode == "hip":
        from kashi import iree_hip as launcher

        launch_api = "hipModuleLaunchKernel"
    else:
        from kashi import iree_cuda as launcher

        launch_api = "cuLaunchKernel"
    from kashi.iree_backend import compile_iree_fx
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    qwen_model_dir = request.getfixturevalue("qwen_model_dir")

    monkeypatch.setenv("KASHI_IREE_EXECUTION", mode)
    compiled_graphs = []
    executions = []

    check = launcher._check

    def record_launch(lib, name, status):
        """Record successful driver launches without replacing the launch."""
        check(lib, name, status)
        if name == launch_api:
            executions.append(name)

    monkeypatch.setattr(launcher, "_check", record_launch)

    def compile_iree(gm, example_inputs):
        """Compile with IREE and require real execution on every graph invocation."""
        result = compile_iree_fx(
            gm, output_dir=tmp_path, decompose_custom_ops=decompose
        )
        compiled_graphs.append(result)

        def run(*args):
            before = len(executions)
            outputs = result.graph(*args)
            # vLLM_SPY separately records actual request invocations after warmup.
            assert len(executions) > before, "no GPU kernel launch during graph call"
            return outputs

        return run

    monkeypatch.setattr(backend_spy, "compile_fx", compile_iree)
    compiled = generate_qwen(
        qwen_model_dir,
        CompilationConfig(
            mode=CompilationMode.DYNAMO_TRACE_ONCE,
            backend=VLLM_BACKEND,
            cudagraph_mode=CUDAGraphMode.NONE,
        ),
        record_generation=True,
        gpu_device=vllm_device,
    )
    reference = generate_qwen(
        qwen_model_dir,
        CompilationConfig(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE),
        gpu_device=vllm_device,
    )

    assert len(compiled_graphs) == 1 and compiled_graphs[0].execution_mode == mode
    assert (
        compiled_graphs[0].hsaco_files
        if mode == "hip"
        else compiled_graphs[0].ptx_files
    )
    assert compiled_graphs[0].kernel_manifest.is_file()
    assert not (compiled_graphs[0].artifact_dir / "module.vmfb").exists()
    if decompose:
        partitioned = (compiled_graphs[0].artifact_dir / "partitioned.mlir").read_text()
        assert "kashi.decomposed:_C.rms_norm#0" in partitioned
        assert "kashi.decomposed:_C.silu_and_mul#0" in partitioned
    assert {14, 2} <= set(VLLM_SPY.token_counts)
    assert_outputs_match(
        compiled,
        reference,
        num_prompts=len(QWEN_PROMPTS),
        max_tokens=QWEN_MAX_TOKENS,
        rtol=1e-4,
        atol=1e-5,
    )
