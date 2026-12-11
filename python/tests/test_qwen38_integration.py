"""Exercise one full-width Qwen3.8-27B GDN and full-attention layer end to end."""

import sys
from pathlib import Path

import gpu_test_utils
import pytest
import torch
from backend_spy import VLLM_BACKEND, VLLM_SPY
from vllm_test_utils import (
    QWEN_MAX_TOKENS,
    assert_outputs_match,
    generate_qwen38,
    qwen38_prompts,
)

pytestmark = pytest.mark.integration
_MIN_GPU_BYTES = 7 * 1024**3
_MIN_CPU_BYTES = 10 * 1024**3


def test_cpu_memory_guard_respects_nested_cgroup_limit(tmp_path, monkeypatch):
    """An ancestor's limit must stop a model that cannot fit in its cgroup."""
    from types import SimpleNamespace

    import psutil

    gib = 1024**3
    root = tmp_path / "cgroup"
    parent = root / "runner"
    child = parent / "job"
    child.mkdir(parents=True)
    (root / "memory.max").write_text("max")
    (root / "memory.current").write_text("0")
    (parent / "memory.max").write_text(str(10 * gib))
    (parent / "memory.current").write_text(str(2 * gib))
    (child / "memory.max").write_text(str(20 * gib))
    (child / "memory.current").write_text(str(1 * gib))
    membership = tmp_path / "membership"
    membership.write_text("0::/runner/job\n")
    real_path = Path

    def scoped_path(path):
        if path == "/proc/self/cgroup":
            return membership
        if path.startswith("/sys/fs/cgroup"):
            return root / path.removeprefix("/sys/fs/cgroup").lstrip("/")
        return real_path(path)

    monkeypatch.setattr(sys.modules[__name__], "Path", scoped_path)
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=40 * gib)
    )
    with pytest.raises(pytest.skip.Exception, match="at least 10 GiB"):
        _require_qwen38_cpu_memory()


def test_gpu_selection_returns_visible_ordinal_for_mig_devices(monkeypatch):
    """The ordinal, not the physical MIG identifier, is valid for device_ids."""
    from types import SimpleNamespace

    monkeypatch.setattr(torch.version, "cuda", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _: (_MIN_GPU_BYTES, _MIN_GPU_BYTES)
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(major=8, uuid=object()),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-first,MIG-second")
    assert (
        gpu_test_utils.select_gpu(min_free_bytes=_MIN_GPU_BYTES, min_cuda_major=8) == 0
    )


def test_gpu_selection_respects_vllm_memory_budget(monkeypatch):
    """A larger free byte count is unusable if vLLM's budget exceeds it."""
    from types import SimpleNamespace

    gib = 1024**3
    memory = [(10 * gib, 16 * gib), (8 * gib, 8 * gib)]
    monkeypatch.setattr(torch.version, "cuda", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: memory[index])
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(major=8)
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert (
        gpu_test_utils.select_gpu(min_free_bytes=_MIN_GPU_BYTES, min_cuda_major=8) == 1
    )


def test_gpu_selection_prefers_a_device_suitable_for_the_large_model(monkeypatch):
    """A session-stable device should not needlessly skip Qwen3.8 tests."""
    from types import SimpleNamespace

    gib = 1024**3
    memory = [(12 * gib, 14 * gib), (8 * gib, 8 * gib)]
    monkeypatch.setattr(torch.version, "cuda", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: memory[index])
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(major=(7, 8)[index]),
    )
    assert (
        gpu_test_utils.select_gpu(
            min_free_bytes=gib, preferred_free_bytes=7 * gib, preferred_cuda_major=8
        )
        == 1
    )


def test_gpu_guard_rechecks_the_selected_device(monkeypatch):
    """A device that lost memory must not run a model that no longer fits."""
    from types import SimpleNamespace

    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (6 * gib, 8 * gib))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index: SimpleNamespace(major=8)
    )
    with pytest.raises(pytest.skip.Exception, match="memory"):
        gpu_test_utils.require_gpu(1, min_free_bytes=7 * gib, min_cuda_major=8)


def _assert_hybrid_attention_layers(*, expect_fp8):
    """Check both attention types and, when requested, real FP8 weights."""
    assert len(VLLM_SPY.calls) == 1
    graph, rebuilt = VLLM_SPY.calls[0]
    assert rebuilt is not graph.forward
    nodes = list(graph.graph.nodes)
    gdn = [node for node in nodes if "gdn_attention_core" in str(node.target)]
    full_attention = [
        node for node in nodes if "unified_attention_with_output" in str(node.target)
    ]
    assert len(gdn) == 1, f"expected one GDN layer, found {len(gdn)}"
    assert len(full_attention) == 1, (
        f"expected one full-attention layer, found {len(full_attention)}"
    )
    assert nodes.index(gdn[0]) < nodes.index(full_attention[0])
    if expect_fp8:
        from vllm.scalar_type import scalar_types

        # vLLM converts block-scaled weights to FNUZ on MI300-series GPUs.
        fp8_tensor = any(
            isinstance(
                value := node.meta.get("val", node.meta.get("example_value")),
                torch.Tensor,
            )
            and value.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
            for node in nodes
        )
        # Marlin stores FP8 codes packed into int32 tensors on GPUs without
        # native FP8, so the operator's scalar type identifies that path.
        packed_fp8 = any(
            "marlin_gemm" in str(node.target)
            and node.kwargs.get("b_q_type_id") == scalar_types.float8_e4m3fn.id
            for node in nodes
        )
        assert fp8_tensor or packed_fp8, "expected FP8 weights or an FP8 Marlin GEMM"
    counts = set(VLLM_SPY.token_counts)
    lengths = [len(prompt["prompt_token_ids"]) for prompt in qwen38_prompts()]
    assert sum(lengths) in counts or set(lengths) <= counts
    assert any(count in counts for count in range(1, len(lengths) + 1))


def _compare(model_dir, compilation_config, *, expect_fp8, rtol=1e-4, gpu_device=None):
    """Compare separate engines using the same two prompts and dummy weights."""
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    compiled = generate_qwen38(
        model_dir, compilation_config, record_generation=True, gpu_device=gpu_device
    )
    reference = generate_qwen38(
        model_dir,
        CompilationConfig(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE),
        gpu_device=gpu_device,
    )
    _assert_hybrid_attention_layers(expect_fp8=expect_fp8)
    assert_outputs_match(
        compiled,
        reference,
        num_prompts=len(qwen38_prompts()),
        max_tokens=QWEN_MAX_TOKENS,
        check_logprob_length=True,
        check_finite=True,
        rtol=rtol,
        atol=1e-5,
        near_tie_message="near tie: token comparison cannot discriminate",
        require_two_logprobs=True,
    )


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("fx", marks=[pytest.mark.cuda, pytest.mark.rocm]),
        pytest.param("cuda", marks=pytest.mark.cuda),
        pytest.param("iree", marks=[pytest.mark.cuda, pytest.mark.rocm]),
    ],
)
def test_qwen38_fp8_gpu_matches_uncompiled(
    request, monkeypatch, tmp_path, mode, vllm_device
):
    """Check FP8 parity for FX, direct CUDA, and IREE VMFB execution."""
    if mode == "cuda" and not torch.version.cuda:
        pytest.skip("direct CUDA execution requires NVIDIA CUDA")
    gpu_test_utils.require_gpu(
        vllm_device,
        min_free_bytes=_MIN_GPU_BYTES,
        min_cuda_major=8 if torch.version.cuda else 0,
    )
    if torch.version.hip:
        from vllm.platforms import current_platform

        if not current_platform.supports_fp8():
            pytest.skip("selected ROCm device does not support FP8")

    import backend_spy
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    model_dir = request.getfixturevalue("qwen38_model_dir")
    executions = []
    if mode != "fx":
        from kashi.iree_backend import compile_iree_fx

        monkeypatch.setenv("KASHI_IREE_EXECUTION", mode)
        if mode == "cuda":
            from kashi import iree_cuda

            check = iree_cuda._check

            def record_launch(lib, name, status):
                check(lib, name, status)
                if name == "cuLaunchKernel":
                    executions.append(name)

            monkeypatch.setattr(iree_cuda, "_check", record_launch)
        else:
            from kashi.iree_runtime import _SegmentTarget

            invoke = _SegmentTarget.__call__

            def record_segment(target, *args):
                result = invoke(target, *args)
                executions.append(target.name)
                return result

            monkeypatch.setattr(_SegmentTarget, "__call__", record_segment)

        def compile_iree(gm, inputs):
            result = compile_iree_fx(gm, output_dir=tmp_path)
            assert result.execution_mode == mode
            assert result.hsaco_files if torch.version.hip else result.ptx_files
            assert result.vmfb_path is not None and result.vmfb_path.is_file()

            def run(*args):
                before = len(executions)
                outputs = result.graph(*args)
                assert len(executions) > before
                return outputs

            return run

        monkeypatch.setattr(backend_spy, "compile_fx", compile_iree)

    # cuBLAS settings are proxied by PyTorch, not stored as attributes that
    # pytest can delete on teardown. A bool assignment also enables split-K.
    matmul = torch.backends.cuda.matmul
    previous = (
        matmul.allow_bf16_reduced_precision_reduction,
        matmul.allow_bf16_reduced_precision_reduction_split_k,
    )
    matmul.allow_bf16_reduced_precision_reduction = True
    try:
        _compare(
            model_dir,
            CompilationConfig(
                mode=CompilationMode.DYNAMO_TRACE_ONCE,
                backend=VLLM_BACKEND,
                cudagraph_mode=CUDAGraphMode.NONE,
            ),
            expect_fp8=True,
            gpu_device=vllm_device,
            # FP8 can amplify BF16 rounding across layers in IREE comparisons.
            rtol=torch.finfo(torch.bfloat16).eps if mode != "fx" else 1e-4,
        )
    finally:
        matmul.allow_bf16_reduced_precision_reduction = previous


def _require_qwen38_cpu_memory():
    """Skip the two-layer model if the host or an ancestor cgroup cannot fit it."""
    import psutil

    available = psutil.virtual_memory().available
    root = Path("/sys/fs/cgroup")
    membership = Path("/proc/self/cgroup")
    group = root
    if membership.is_file():
        for line in membership.read_text().splitlines():
            if line.startswith("0::"):
                group = root / line[3:].lstrip("/")
                break
    # A cgroup can have ample space while an ancestor limits the whole job.
    # Check every level, including the root, against that level's own usage.
    while True:
        limit = group / "memory.max"
        usage = group / "memory.current"
        if limit.is_file() and usage.is_file():
            raw = limit.read_text().strip()
            if raw != "max":
                available = min(available, int(raw) - int(usage.read_text()))
        if group == root:
            break
        group = group.parent
    if available < _MIN_CPU_BYTES:
        pytest.skip(
            "two-layer Qwen3.8 BF16 requires at least 10 GiB of available CPU memory"
        )


@pytest.mark.parametrize("qwen38_model_dir", ["bf16", "fp8"], indirect=True)
@pytest.mark.skipif(
    bool(torch.version.cuda or torch.version.hip), reason="CPU vLLM wheel required"
)
def test_qwen38_cpu_matches_uncompiled(qwen38_model_dir, request):
    """Run BF16 and, on supported CPUs, FP8 two-layer model parity."""
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    variant = request.node.callspec.params["qwen38_model_dir"]
    if variant == "fp8":
        from vllm import _custom_ops as ops

        has_amx = getattr(torch.cpu, "_is_amx_tile_supported", lambda: False)()
        if not has_amx or not getattr(ops, "_supports_cpu_fp8_w8a16", False):
            pytest.skip(
                "vLLM block-FP8 CPU kernels require AMX and the compiled FP8 op"
            )

    _require_qwen38_cpu_memory()
    _compare(
        qwen38_model_dir,
        CompilationConfig(
            mode=CompilationMode.DYNAMO_TRACE_ONCE,
            backend=VLLM_BACKEND,
            cudagraph_mode=CUDAGraphMode.NONE,
        ),
        expect_fp8=variant == "fp8",
    )


@pytest.mark.parametrize("qwen38_model_dir", ["bf16"], indirect=True)
@pytest.mark.skipif(
    bool(torch.version.cuda or torch.version.hip), reason="CPU vLLM wheel required"
)
def test_qwen38_iree_cpu_matches_uncompiled(qwen38_model_dir, monkeypatch, tmp_path):
    """Run BF16 Qwen3.8 generation with LLVM CPU kernels and check vLLM parity."""
    import backend_spy
    from kashi.iree_backend import compile_iree_fx
    from kashi.iree_runtime import _SegmentTarget
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    _require_qwen38_cpu_memory()
    monkeypatch.setenv("KASHI_IREE_EXECUTION", "iree")
    invoke = _SegmentTarget.__call__
    cpu = torch.device("cpu")
    executions = 0

    def record_segment(target, *args):
        nonlocal executions
        assert target.runtime.device == cpu
        result = invoke(target, *args)
        executions += 1
        return result

    def compile_iree(gm, _inputs):
        compilation = compile_iree_fx(gm, output_dir=tmp_path)
        assert compilation.vmfb_path is not None and compilation.vmfb_path.is_file()

        def run(*args):
            # Require a compiled CPU call during generation, not just warmup.
            before = executions
            result = compilation.graph(*args)
            assert executions > before
            return result

        return run

    monkeypatch.setattr(_SegmentTarget, "__call__", record_segment)
    monkeypatch.setattr(backend_spy, "compile_fx", compile_iree)
    _compare(
        qwen38_model_dir,
        CompilationConfig(
            mode=CompilationMode.DYNAMO_TRACE_ONCE,
            backend=VLLM_BACKEND,
            cudagraph_mode=CUDAGraphMode.NONE,
        ),
        expect_fp8=False,
    )
