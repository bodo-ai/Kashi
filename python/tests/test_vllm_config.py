"""Keep FP8 backend selection scoped and preserve explicit vLLM settings."""

import os
from types import SimpleNamespace

import pytest
from kashi.vllm_config import configure_fp8_gemm
from vllm.config import KernelConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear import _get_linear_backend

_NON_LINEAR_FLAGS = (
    "VLLM_ROCM_USE_AITER_RMSNORM",
    "VLLM_ROCM_USE_AITER_MHA",
    "VLLM_ROCM_USE_AITER_MLA",
    "VLLM_ROCM_USE_AITER_MOE",
    "VLLM_ROCM_USE_AITER_CUSTOM_AR",
    "VLLM_ROCM_USE_AITER_TRITON_GEMM",
)


@pytest.mark.parametrize(
    "backend,expected", [("auto", "cutlass"), ("triton", "triton"), ("aiter", "aiter")]
)
def test_fp8_selection_preserves_other_linear_backends(monkeypatch, backend, expected):
    """Other quantization schemes retain an explicitly selected global backend."""
    for name in (
        "VLLM_ROCM_USE_AITER",
        "VLLM_ROCM_USE_AITER_LINEAR",
        *_NON_LINEAR_FLAGS,
        "AITER_LOG_TUNED_CONFIG",
    ):
        # Track absent variables too: the helper writes os.environ directly.
        monkeypatch.setenv(name, "0")
        monkeypatch.delenv(name)
    options = configure_fp8_gemm(backend)
    config = SimpleNamespace(
        kernel_config=KernelConfig(
            linear_backend="cutlass", **options.get("kernel_config", {})
        ),
    )
    with set_current_vllm_config(config):
        assert _get_linear_backend(quantization="fp8_block_w8a8") == expected
        assert _get_linear_backend(quantization="int8") == "cutlass"
    if backend == "aiter":
        assert os.environ["VLLM_ROCM_USE_AITER"] == "1"
        assert os.environ["VLLM_ROCM_USE_AITER_LINEAR"] == "1"
        for name in _NON_LINEAR_FLAGS:
            assert os.environ[name] == "0"
        assert options["additional_config"]["gdn_prefill_backend"] == "triton"
        assert os.environ["AITER_LOG_TUNED_CONFIG"] == "1"
    else:
        assert "VLLM_ROCM_USE_AITER" not in os.environ


def test_aiter_selection_preserves_explicit_norm_and_diagnostics(monkeypatch):
    """Explicit RMSNorm and logging choices remain the user's, even for GEMM selection."""
    for name in ("VLLM_ROCM_USE_AITER", "VLLM_ROCM_USE_AITER_LINEAR"):
        monkeypatch.setenv(name, "0")
    for name in _NON_LINEAR_FLAGS:
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("AITER_LOG_TUNED_CONFIG", "0")
    additional = {"gdn_prefill_backend": "aiter_flydsl", "other_option": True}
    options = configure_fp8_gemm("aiter", additional_config=additional)
    assert os.environ["VLLM_ROCM_USE_AITER"] == "1"
    assert os.environ["VLLM_ROCM_USE_AITER_LINEAR"] == "1"
    for name in _NON_LINEAR_FLAGS:
        assert os.environ[name] == "1"
    assert options["additional_config"] == additional
    assert os.environ["AITER_LOG_TUNED_CONFIG"] == "0"


def test_auto_selection_preserves_inherited_aiter_settings(monkeypatch):
    """The default must not undo a backend configured outside Kashi."""
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_LINEAR", "0")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_RMSNORM", "1")
    configure_fp8_gemm("auto")
    assert os.environ["VLLM_ROCM_USE_AITER"] == "1"
    assert os.environ["VLLM_ROCM_USE_AITER_LINEAR"] == "0"
    assert os.environ["VLLM_ROCM_USE_AITER_RMSNORM"] == "1"


def test_invalid_backend_does_not_modify_environment(monkeypatch):
    """Reject an unsupported backend before making process-wide changes."""
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "0")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_LINEAR", "0")
    before = dict(os.environ)
    with pytest.raises(ValueError, match="FP8 GEMM backend"):
        configure_fp8_gemm("unknown")
    assert dict(os.environ) == before
