"""Shared setup, generation and parity checks for the vLLM integration tests."""

import gc
import multiprocessing
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from unittest.mock import patch

import torch
from backend_spy import VLLM_SPY
from gpu_test_utils import GPU_MEMORY_UTILIZATION


@dataclass(frozen=True)
class GenerationResult:
    """Request lengths, pre-sampler scores and successful request-only graph replays."""

    token_counts: tuple[int, ...]
    logprobs: tuple[torch.Tensor, ...]
    cudagraph_replays: int = 0


# Local configs and token IDs avoid downloading a model or tokenizer. A head
# size of 64 is supported by both vLLM's CPU and GPU attention backends.
SIMPLE_VLLM_CONFIG = {
    "architectures": ["SimpleVllmForCausalLM"],
    "model_type": "llama",
    "hidden_size": 128,
    "num_attention_heads": 2,  # head size 64; CPU attention rejects 16
    "num_key_value_heads": 2,
    "num_hidden_layers": 1,
    "intermediate_size": 256,
    "vocab_size": 128,
    "max_position_embeddings": 256,
    "torch_dtype": "float32",
}

QWEN_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "hidden_size": 128,
    "head_dim": 64,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "num_hidden_layers": 1,
    "intermediate_size": 256,
    "vocab_size": 128,
    "max_position_embeddings": 128,
    "torch_dtype": "float32",
}
QWEN_PROMPTS = [
    {"prompt_token_ids": [1, 2, 3, 4, 5]},
    {"prompt_token_ids": [10, 11, 12, 13, 14, 15, 16, 17, 18]},
]
QWEN_MAX_TOKENS = 4
_QWEN38_WEIGHT_SEED = 20
# Preserve the backend-specific prompts independently of the numerical comparison.
_QWEN38_TRITON_PROMPTS = [
    {"prompt_token_ids": [1, 2, 3, 4, 6]},
    {"prompt_token_ids": [10, 11, 12, 13, 14, 15, 16, 17, 19]},
]
# ROCm uses distinct tokens with the same prefill and decode batch sizes.
_QWEN38_ROCM_PROMPTS = [
    {"prompt_token_ids": [1, 2, 3, 4, 8]},
    {"prompt_token_ids": [10, 11, 12, 13, 14, 15, 16, 17, 21]},
]


def qwen38_prompts():
    if torch.version.hip:
        return _QWEN38_ROCM_PROMPTS
    return (
        _QWEN38_TRITON_PROMPTS
        if os.environ.get("KASHI_TEST_QWEN38_TRITON") == "1"
        else QWEN_PROMPTS
    )


@contextmanager
def vllm_test_environment(
    monkeypatch, *, cpu_cache_space, offline=False, clear_after=False
):
    """Isolate vLLM settings and the backend spy, restoring Inductor safely."""
    import torch._inductor.config

    for name, value in {
        "VLLM_USE_AOT_COMPILE": "0",  # the spy returns a Python callable
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",  # keep the spy in-process
        "VLLM_DISABLE_COMPILE_CACHE": "1",  # require a fresh backend invocation
        # vLLM defaults Qwen3.5-architecture models to breakable CUDA graphs on
        # GPUs, which forces compilation mode NONE and bypasses the backend.
        "VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
    }.items():
        monkeypatch.setenv(name, value)
    if offline:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    if cpu_cache_space is None:
        # An inherited legacy setting otherwise overrides the bounded cache size.
        monkeypatch.delenv("VLLM_CPU_KVCACHE_SPACE", raising=False)
        # A previous in-process engine may have cached different environment values.
        from vllm import envs

        envs.disable_envs_cache()
    else:
        monkeypatch.setenv("VLLM_CPU_KVCACHE_SPACE", cpu_cache_space)

    VLLM_SPY.clear()
    # PyTorch's config module needs its own patch context: pytest's setattr
    # undo deletes the proxied setting and breaks later in-process tests.
    # vLLM's CPU sampler's precompiled-header build can fail with macOS clang.
    try:
        with torch._inductor.config.patch(cpp_cache_precompile_headers=False):
            yield
    finally:
        if clear_after:
            VLLM_SPY.clear()


def fill_weights(model, *, seed, scale, norm_scale=None):
    """Fill sorted parameters with deterministic CPU values, optionally scaling norms around one."""
    # Dummy-load values are too small to make attention and logits distinguishable.
    # Use the same CPU-generated values for both engines, including on GPU.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, param in sorted(model.named_parameters()):
            values = torch.randn(param.shape, generator=generator)
            if norm_scale is not None and "norm.weight" in name:
                values = 1.0 + norm_scale * values
            else:
                values = scale * values
            param.copy_(values)


def fill_qwen38_weights(model, *, seed=_QWEN38_WEIGHT_SEED):
    """Initialize distinct layer weights and valid scales before vLLM packs them.

    vLLM's dummy loader repeats its seed for each tensor. Distinct seeds make
    erroneous cross-layer weight reuse observable. Initializing scales before
    kernel processing also preserves transformations such as Marlin's bias.

    Args:
        model: vLLM model whose parameters have already been loaded.
        seed: Base seed for deterministic per-parameter generators.
    """
    from vllm.model_executor.model_loader.weight_utils import (
        initialize_single_dummy_weight,
    )

    generators = {}
    with torch.no_grad():
        for index, (name, param) in enumerate(sorted(model.named_parameters())):
            if name.endswith("weight_scale_inv"):
                param.fill_(0.01)
            elif name.endswith(("embed_tokens.weight", "lm_head.weight")):
                if param.device not in generators:
                    generators[param.device] = torch.Generator(
                        device=param.device
                    ).manual_seed(seed)
                param.uniform_(-0.02, 0.02, generator=generators[param.device])
            elif param.dtype == torch.float8_e4m3fn or (
                "layers." in name and name.endswith(".weight")
            ):
                initialize_single_dummy_weight(param, seed=seed + index, name=name)


def generate(
    model_dir,
    compilation_config,
    prompts,
    *,
    weight_seed,
    weight_scale,
    norm_scale=None,
    engine_options,
    sampling_options,
    generation_options=None,
    record_generation=False,
    dtype="float32",
    weights_preinitialized=False,
    gpu_device=None,
) -> GenerationResult:
    """Capture pre-sampler scores on fixed prefixes and always clean up vLLM."""
    from vllm import LLM, SamplingParams
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

    if gpu_device is not None:
        # vLLM integer IDs use CUDA_VISIBLE_DEVICES-relative ordinals, like torch.
        engine_options = {**engine_options, "device_ids": [gpu_device]}
    # The startup warmup compiles a random sampler that can abort in Triton
    # on Linux CPU. These tests exercise greedy decoding, not sampler warmup.
    kernel_config = {"enable_jit_warmup": False}
    kernel_config.update(engine_options.get("kernel_config", {}))
    engine_options = {**engine_options, "kernel_config": kernel_config}
    llm = None
    try:
        llm = LLM(
            model=str(model_dir),
            skip_tokenizer_init=True,
            load_format="dummy",
            dtype=dtype,
            kv_cache_memory_bytes=64 * 1024 * 1024,
            compilation_config=compilation_config,
            **engine_options,
        )
        if not weights_preinitialized:
            llm.apply_model(
                partial(
                    fill_weights,
                    seed=weight_seed,
                    scale=weight_scale,
                    norm_scale=norm_scale,
                )
            )
        if record_generation:
            # Exclude vLLM's startup/profile calls: these counts must come from
            # the actual requests, not warmup of the compiled graph.
            VLLM_SPY.token_counts.clear()
        (model_type,) = llm.apply_model(type)
        original_compute_logits = model_type.compute_logits
        logprobs = []

        def compute_logits(model, *args, **kwargs):
            """Retain normalized scores before the sampler masks the vocabulary."""
            logits = original_compute_logits(model, *args, **kwargs)
            logprobs.append(logits.detach().float().log_softmax(-1).cpu())
            return logits

        # Force the same prefixes without changing the model's unmasked scores.
        sampling_params = SamplingParams(
            **{**sampling_options, "allowed_token_ids": [1]}
        )
        replays = 0
        original_replay = torch.cuda.CUDAGraph.replay

        def replay(graph):
            """Count successful real replays during requests, excluding startup."""
            nonlocal replays
            result = original_replay(graph)
            replays += 1
            return result

        with (
            patch.object(model_type, "compute_logits", compute_logits),
            patch.object(torch.cuda.CUDAGraph, "replay", replay)
            if record_generation
            else nullcontext(),
        ):
            outputs = llm.generate(
                prompts, sampling_params, **(generation_options or {})
            )
        return GenerationResult(
            token_counts=tuple(len(output.outputs[0].token_ids) for output in outputs),
            logprobs=tuple(logprobs),
            cudagraph_replays=replays,
        )
    finally:
        try:
            if llm is not None:
                # vLLM's bytecode hook registry holds bound model methods and
                # can pin GPU weights until the engine's weakref finalizer runs.
                # Invoke that registered finalizer while the model is reachable,
                # before shutdown drops the runner's model reference.
                engine = llm.llm_engine
                finalizer = getattr(engine, "_finalizer", None)
                if finalizer is not None:
                    finalizer()
                engine.engine_core.shutdown()
        finally:
            del llm
            gc.collect()
            cleanup_dist_env_and_memory()


def generate_qwen(
    model_dir, compilation_config, *, record_generation=False, gpu_device=None
) -> GenerationResult:
    """Run the offline Qwen3 configuration with fixed seeds and engine options."""
    return generate(
        model_dir,
        compilation_config,
        QWEN_PROMPTS,
        weight_seed=42,
        weight_scale=0.15,
        norm_scale=0.1,
        engine_options={
            "max_model_len": 64,
            "max_num_batched_tokens": 64,
            "max_num_seqs": 2,
            "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
            "enable_chunked_prefill": False,
            "enable_prefix_caching": False,
            "async_scheduling": False,
            "seed": 42,
        },
        sampling_options={
            "max_tokens": QWEN_MAX_TOKENS,
            "temperature": 0,
            "seed": 42,
            "ignore_eos": True,
        },
        generation_options={"use_tqdm": False},
        record_generation=record_generation,
        gpu_device=gpu_device,
    )


@contextmanager
def _qwen38_dummy_loader(*, unfused_fp8_activation=False, unfused_qk_norm_rope=False):
    """Initialize checkpoint tensors and optionally expose ops before packing."""
    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

    original = DummyModelLoader.load_weights

    def load_weights(loader, model, model_config):
        original(loader, model, model_config)
        fill_qwen38_weights(model)
        if unfused_fp8_activation or unfused_qk_norm_rope:
            for layer in model.language_model.model.layers:
                if unfused_fp8_activation:
                    # Preserve native/Marlin GEMMs while exposing the activation.
                    layer.mlp.down_proj.requires_unquantized_input = True
                if unfused_qk_norm_rope and layer.layer_type == "full_attention":
                    # Expose normalization instead of vLLM's fused Q/K kernel.
                    attention = layer.self_attn
                    attention.use_fused_qk_norm_rope_gate = False
                    # HIP's registered MRoPE wrapper shares CUDA's Triton kernel
                    # but exposes the operator to decomposition.
                    attention.rotary_emb._forward_method = (
                        attention.rotary_emb.forward_hip
                    )

    # These integration engines disable multiprocessing, so the patch is
    # local to the model load and is restored even if initialization fails.
    with patch.object(DummyModelLoader, "load_weights", load_weights):
        yield


@contextmanager
def _qwen38_compilable_model():
    """Select vLLM's torch.compile Qwen3.5 model instead of the GPU eager one.

    On CUDA and ROCm, vLLM maps Qwen3.5 architectures to eager models without
    ``@support_torch_compile``, so the backend under test is never invoked.
    """
    from vllm import ModelRegistry

    # These integration engines disable multiprocessing, so the in-process
    # registry decides the model class. The original entry is always restored.
    with patch.dict(ModelRegistry.models):
        ModelRegistry.register_model(
            "Qwen3_5ForConditionalGeneration",
            "vllm.model_executor.models.qwen3_5:Qwen3_5ForConditionalGeneration",
        )
        yield


@contextmanager
def _qwen38_cpu_attention_profile():
    """Initialize skipped CPU attention outputs during vLLM's dummy profile run."""
    from vllm.platforms import current_platform

    if not current_platform.is_cpu():
        yield
        return

    from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackendImpl

    original = CPUAttentionBackendImpl.forward

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        result = original(
            self,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
        )
        if attn_metadata is None:
            # vLLM's profiling branch skips attention but leaves its output
            # unwritten. The dummy sampler still consumes the resulting logits;
            # allocator NaNs make Triton's interpreted argmax raise. Real
            # attention calls have metadata and retain the original behavior.
            output.zero_()
        return result

    # These test engines run in-process, and the original method is restored
    # even if model loading or inference fails.
    with patch.object(CPUAttentionBackendImpl, "forward", forward):
        yield


@contextmanager
def _qwen38_fp8_gemm(backend, additional_config):
    """Configure one engine; AITER callers run in a fresh preconfigured process."""
    from kashi.vllm_config import configure_fp8_gemm
    from vllm import envs

    previous_getattr = envs.__getattr__
    try:
        with patch.dict(os.environ):
            options = configure_fp8_gemm(backend, additional_config=additional_config)
            envs.disable_envs_cache()
            yield options
    finally:
        envs.__getattr__ = previous_getattr


def generate_qwen38(
    model_dir,
    compilation_config,
    *,
    record_generation=False,
    gpu_device=None,
    unfused_fp8_activation=False,
    unfused_qk_norm_rope=False,
    fp8_gemm_backend="auto",
) -> GenerationResult:
    """Generate fixed-token completions from a two-layer Qwen3.8 model.

    Args:
        model_dir: Offline model configuration directory.
        compilation_config: vLLM compilation mode and backend selection.
        record_generation: Keep backend token counts for request invocations.
        gpu_device: Visible CUDA ordinal, or None for the platform default.
        unfused_fp8_activation: Keep SiLU separate from activation quantization
            without changing the selected FP8 GEMM implementation.
        unfused_qk_norm_rope: Expose separate Q/K normalization and registered
            MRoPE instead of upstream fused/direct-Triton kernels for coverage.
        fp8_gemm_backend: Select auto, triton or aiter block-scaled FP8 GEMMs;
            the legacy Triton test override applies only to auto selection.

    Returns:
        Request token counts and normalized full-vocabulary scores.
    """
    triton_gdn = os.environ.get("KASHI_TEST_QWEN38_TRITON") == "1"
    backend = (
        "triton" if fp8_gemm_backend == "auto" and triton_gdn else fp8_gemm_backend
    )
    # Hold GDN prefill fixed when comparing FP8 GEMM implementations.
    additional_config = {"gdn_prefill_backend": "triton"} if backend != "auto" else None
    with (
        _qwen38_fp8_gemm(backend, additional_config) as kernel_options,
        _qwen38_compilable_model(),
        _qwen38_dummy_loader(
            unfused_fp8_activation=unfused_fp8_activation,
            unfused_qk_norm_rope=unfused_qk_norm_rope,
        ),
        _qwen38_cpu_attention_profile(),
    ):
        return generate(
            model_dir,
            compilation_config,
            qwen38_prompts(),
            weight_seed=_QWEN38_WEIGHT_SEED,
            weight_scale=0.15,
            dtype="bfloat16",
            weights_preinitialized=True,
            engine_options={
                "language_model_only": True,
                "max_model_len": 64,
                "max_num_batched_tokens": 64,
                "max_num_seqs": 2,
                "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
                "enable_chunked_prefill": False,
                "enable_prefix_caching": False,
                "async_scheduling": False,
                "seed": 42,
                **kernel_options,
            },
            sampling_options={
                "max_tokens": QWEN_MAX_TOKENS,
                "temperature": 0,
                "seed": 42,
                "ignore_eos": True,
            },
            generation_options={"use_tqdm": False},
            record_generation=record_generation,
            gpu_device=gpu_device,
        )


def run_aiter_test_in_subprocess(monkeypatch, nodeid):
    """Run a pytest node in a fresh process with AITER flags set before import.

    ``monkeypatch`` restores the parent's environment; ``nodeid`` selects the
    exact case. Return True when the child handled it, or False in that child
    so its caller executes the actual assertions.
    """
    if os.environ.get("KASHI_AITER_TEST_CASE") == nodeid:
        return False
    from kashi.vllm_config import configure_fp8_gemm

    # vLLM freezes GDN and fusion choices at import, before test setup.
    with monkeypatch.context() as child_env:
        child_env.setenv("KASHI_AITER_TEST_CASE", nodeid)
        for name in (
            "VLLM_ROCM_USE_AITER_RMSNORM",
            "VLLM_ROCM_USE_AITER_MHA",
            "VLLM_ROCM_USE_AITER_MLA",
            "VLLM_ROCM_USE_AITER_MOE",
            "VLLM_ROCM_USE_AITER_CUSTOM_AR",
            "VLLM_ROCM_USE_AITER_TRITON_GEMM",
        ):
            child_env.setenv(name, "0")
        # Track direct helper writes so the parent environment stays unchanged.
        child_env.setenv("VLLM_ROCM_USE_AITER", "1")
        child_env.setenv("VLLM_ROCM_USE_AITER_LINEAR", "1")
        child_env.setenv("AITER_LOG_TUNED_CONFIG", "1")
        configure_fp8_gemm("aiter")
        entrypoint = ["-m", "pytest"]
        if os.environ.get("VGPU_GPU") == "amd/mi300x":
            entrypoint = [".github/scripts/test-rocm-python.py", "--overlay"]
        subprocess.run(
            [sys.executable, *entrypoint, "-vv", "--tb=short", nodeid],
            check=True,
        )
    return True


def _qwen38_reference_worker(connection, model_dir, bf16_reductions, **model_options):
    """Preserve numerical settings and transferred storage in the fresh worker."""
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = bf16_reductions
    with connection:
        result = generate_qwen38(
            model_dir,
            CompilationConfig(
                mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
            ),
            fp8_gemm_backend="triton",
            **model_options,
        )
        connection.send(result)
        # PyTorch transfers storage handles whose sender must remain alive.
        connection.recv()


def generate_qwen38_reference(model_dir, **model_options):
    """Generate Triton scores with the compiled engine's non-GEMM settings.

    Pass the same ``model_dir``, GPU and activation and Q/K fusion options as
    the compiled call to ``generate_qwen38``. Retain AITER feature flags and
    BF16 reduction settings. Return a GenerationResult with CPU scores; the
    worker remains alive until their storage is received by the parent.
    """
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe()
    matmul = torch.backends.cuda.matmul
    bf16_reductions = (
        matmul.allow_bf16_reduced_precision_reduction,
        matmul.allow_bf16_reduced_precision_reduction_split_k,
    )
    worker = context.Process(
        target=_qwen38_reference_worker,
        args=(sender, model_dir, bf16_reductions),
        kwargs=model_options,
    )
    # Only kernel_config changes: the master flag also controls GDN decode.
    worker.start()
    sender.close()
    try:
        result = receiver.recv()
        receiver.send(None)
    finally:
        receiver.close()
        worker.join()
    assert worker.exitcode == 0, "uncompiled Triton reference process failed"
    return result


def assert_no_weight_sized_copies(events, weight_shapes):
    """Reject weight materialization in CPU-profiler ``events``.

    ``weight_shapes`` identifies persistent weights whose per-call copies are
    forbidden; smaller activation copies remain allowed.
    """
    copy_ops = {
        "aten::clone",
        "aten::contiguous",
        "aten::to",
        "aten::_to_copy",
        "aten::copy_",
    }
    copies = [
        (event.name, event.input_shapes)
        for event in events
        if event.name in copy_ops
        and any(tuple(shape) in weight_shapes for shape in event.input_shapes)
    ]
    assert not copies, f"per-invocation weight-sized copies: {copies}"


def assert_outputs_match(
    actual: GenerationResult,
    expected: GenerationResult,
    *,
    num_prompts=None,
    max_tokens=None,
    rtol=1e-4,
    atol=1e-5,
):
    """Require matching request sizes and bounded finite scores for every class."""
    assert len(actual.token_counts) == len(expected.token_counts)
    if num_prompts is not None:
        assert len(actual.token_counts) == num_prompts
    assert actual.token_counts == expected.token_counts
    if max_tokens is not None:
        assert all(count == max_tokens for count in actual.token_counts)
    assert len(actual.logprobs) == len(expected.logprobs)
    score_rows = 0
    for got, want in zip(actual.logprobs, expected.logprobs, strict=True):
        assert got.ndim == want.ndim == 2
        assert got.shape == want.shape
        assert torch.isfinite(got).all(), "actual scores must be finite"
        assert torch.isfinite(want).all(), "expected scores must be finite"
        torch.testing.assert_close(got, want, rtol=rtol, atol=atol)
        score_rows += got.shape[0]
    assert score_rows == sum(actual.token_counts)
