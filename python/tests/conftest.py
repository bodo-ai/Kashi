"""Shared fixtures for the Python test suite."""

import json
import os
import sys
from pathlib import Path

import gpu_test_utils
import pytest
import torch
from vllm_test_utils import QWEN_CONFIG, SIMPLE_VLLM_CONFIG, vllm_test_environment

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_MODELS_DIR = Path(__file__).resolve().parent / "models"


def pytest_collection_modifyitems(config, items):
    backend = os.environ.get("KASHI_TEST_BACKEND", "cpu")
    if backend not in {"cpu", "cuda", "rocm"}:
        raise pytest.UsageError("KASHI_TEST_BACKEND must be cpu, cuda, or rocm")
    selected, deselected = [], []
    for item in items:
        if backend == "cpu":
            matches = not (
                item.get_closest_marker("cuda") or item.get_closest_marker("rocm")
            )
        else:
            matches = item.get_closest_marker(backend) is not None
        (selected if matches else deselected).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected


@pytest.fixture(scope="session")
def require_cuda():
    """Skip execution unless PyTorch can use an NVIDIA CUDA device."""
    if not torch.version.cuda or not torch.cuda.is_available():
        pytest.skip("CUDA device required")


@pytest.fixture
def repo_root():
    """Root of the repository checkout."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def vllm_gpu_device():
    """Select one visible GPU because vLLM retains its mapping process-wide."""
    if not torch.version.cuda or not torch.cuda.is_available():
        return None
    # Prefer a device that can run the large FP8 test, but permit the smaller
    # SimpleVllm test (which budgets 50%) when no GPU can run Qwen3.8.
    return gpu_test_utils.select_gpu(
        min_free_bytes=0,
        min_gpu_memory_utilization=0.5,
        preferred_free_bytes=7 * 1024**3,
        preferred_cuda_major=8,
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
