"""Shared fixtures for the Python test suite."""

import json
import sys
from functools import cache
from pathlib import Path

import gpu_test_utils
import pytest
import torch
from vllm_test_utils import QWEN_CONFIG, SIMPLE_VLLM_CONFIG, vllm_test_environment

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_MODELS_DIR = Path(__file__).resolve().parent / "models"


@cache
def _probe_cuda_target(capability):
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


@pytest.fixture(autouse=True)
def _cuda_compile_target(request, monkeypatch):
    if (
        request.node.get_closest_marker("cuda")
        and torch.version.cuda
        and torch.cuda.is_available()
    ):
        monkeypatch.setenv(
            "IREE_CUDA_TARGET", _probe_cuda_target(torch.cuda.get_device_capability())
        )


@pytest.fixture
def repo_root():
    """Root of the repository checkout."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def vllm_gpu_device():
    """Select one visible GPU because vLLM retains its mapping process-wide."""
    if not (torch.version.cuda or torch.version.hip) or not torch.cuda.is_available():
        return None
    # Prefer a device that can run the large FP8 test, but permit the smaller
    # SimpleVllm test (which budgets 50%) when no GPU can run Qwen3.8.
    return gpu_test_utils.select_gpu(
        min_free_bytes=0,
        min_gpu_memory_utilization=0.5,
        preferred_free_bytes=7 * 1024**3,
        preferred_cuda_major=8 if torch.version.cuda else 0,
    )


@pytest.fixture
def vllm_device(vllm_gpu_device):
    """Bind the test thread to the selected GPU and restore it afterward."""
    if vllm_gpu_device is None:
        yield None
    else:
        with torch.cuda.device(vllm_gpu_device):
            yield vllm_gpu_device


@pytest.fixture
def simple_vllm_model_dir(tmp_path, monkeypatch):
    """Register the local SimpleVllm model and provide its isolated configuration."""
    with vllm_test_environment(monkeypatch, cpu_cache_space="1"):
        sys.path.insert(0, str(TEST_MODELS_DIR))
        try:
            from simple_vllm_model import SimpleVllmForCausalLM
        finally:
            sys.path.pop(0)
        from vllm import ModelRegistry

        ModelRegistry.register_model("SimpleVllmForCausalLM", SimpleVllmForCausalLM)
        (tmp_path / "config.json").write_text(json.dumps(SIMPLE_VLLM_CONFIG))
        yield tmp_path


@pytest.fixture
def qwen_model_dir(tmp_path, monkeypatch):
    """Provide an offline Qwen3 configuration and isolate vLLM test settings."""
    with vllm_test_environment(
        monkeypatch, cpu_cache_space=None, offline=True, clear_after=True
    ):
        (tmp_path / "config.json").write_text(json.dumps(QWEN_CONFIG))
        yield tmp_path


@pytest.fixture
def qwen38_model_dir(tmp_path, monkeypatch, request):
    """Provide a two-layer model with GDN and full attention.

    The full model uses three GDN layers per full-attention layer. The reduced
    model uses one of each with dummy weights so both paths fit in GPU tests.

    The BF16 variant is the unquantized base model for CPU hosts without AMX
    FP8 support; GPU parity uses the original block-FP8 configuration.
    """
    config = json.loads((TEST_MODELS_DIR / "qwen38_27b_config.json").read_text())
    variant = getattr(request, "param", "fp8")
    if variant == "bf16":
        config.pop("quantization_config")
    elif variant != "fp8":
        raise ValueError(f"Unsupported Qwen3.8 test variant: {variant}")
    with vllm_test_environment(
        monkeypatch, cpu_cache_space=None, offline=True, clear_after=True
    ):
        (tmp_path / "config.json").write_text(json.dumps(config))
        yield tmp_path
