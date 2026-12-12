"""Shared setup, generation and parity checks for the vLLM integration tests."""

import gc
import math
import os
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch
from backend_spy import VLLM_SPY
from gpu_test_utils import GPU_MEMORY_UTILIZATION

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
# Same prompt lengths, with distinct top-two BF16 scores on simulated H100.
_QWEN38_TRITON_PROMPTS = [
    {"prompt_token_ids": [1, 2, 3, 4, 6]},
    {"prompt_token_ids": [10, 11, 12, 13, 14, 15, 16, 17, 19]},
]
# Same prompt lengths; on simulated MI300X the default prompts tie exactly in
# BF16, while these keep top-two scores at least four BF16 ULPs apart.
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
    The seed avoids tied top-token scores for the fixed prompts on the tested
    GPUs with both full and reduced-precision BF16 reductions.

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
):
    """Generate completions from a seeded dummy model and always clean up vLLM."""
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
        outputs = llm.generate(
            prompts, SamplingParams(**sampling_options), **(generation_options or {})
        )
        return [output.outputs[0] for output in outputs]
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
):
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
            "logprobs": 5,
            "ignore_eos": True,
        },
        generation_options={"use_tqdm": False},
        record_generation=record_generation,
        gpu_device=gpu_device,
    )


@contextmanager
def _qwen38_dummy_loader():
    """Initialize raw checkpoint-format tensors before vLLM's kernel packing."""
    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

    original = DummyModelLoader.load_weights

    def load_weights(loader, model, model_config):
        original(loader, model, model_config)
        fill_qwen38_weights(model)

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


def generate_qwen38(
    model_dir, compilation_config, *, record_generation=False, gpu_device=None
):
    """Generate fixed-token completions from a two-layer Qwen3.8 model.

    Args:
        model_dir: Offline model configuration directory.
        compilation_config: vLLM compilation mode and backend selection.
        record_generation: Keep backend token counts for request invocations.
        gpu_device: Visible CUDA ordinal, or None for the platform default.

    Returns:
        The first completion for each fixed prompt, including log probabilities.
    """
    kernel_options = (
        {
            "kernel_config": {"linear_backend_per_quant": {"fp8_block_w8a8": "triton"}},
            "additional_config": {"gdn_prefill_backend": "triton"},
        }
        if os.environ.get("KASHI_TEST_QWEN38_TRITON") == "1"
        else {}
    )
    with (
        _qwen38_compilable_model(),
        _qwen38_dummy_loader(),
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
                "logprobs": 5,
                "ignore_eos": True,
            },
            generation_options={"use_tqdm": False},
            record_generation=record_generation,
            gpu_device=gpu_device,
        )


def assert_outputs_match(
    actual,
    expected,
    *,
    num_prompts=None,
    max_tokens=None,
    check_logprob_length=False,
    check_finite=False,
    rtol=None,
    atol=None,
    near_tie_message=None,
    require_two_logprobs=False,
):
    """Compare token IDs and selected log-probabilities with optional model-specific checks."""
    if num_prompts is not None:
        assert len(actual) == len(expected) == num_prompts
    close_options = {}
    if rtol is not None:
        close_options["rtol"] = rtol
    if atol is not None:
        close_options["atol"] = atol
    for got, want in zip(actual, expected, strict=True):
        if max_tokens is not None:
            assert len(got.token_ids) == len(want.token_ids) == max_tokens
        assert list(got.token_ids) == list(want.token_ids)
        if check_logprob_length:
            assert got.logprobs is not None and want.logprobs is not None
            assert len(got.logprobs) == len(want.logprobs) == max_tokens
        for token, got_step, want_step in zip(
            want.token_ids, got.logprobs, want.logprobs, strict=True
        ):
            got_logprob = got_step[token].logprob
            want_logprob = want_step[token].logprob
            if check_finite:
                assert math.isfinite(got_logprob) and math.isfinite(want_logprob)
            torch.testing.assert_close(
                torch.tensor(got_logprob), torch.tensor(want_logprob), **close_options
            )
            if near_tie_message is not None:
                top = sorted((lp.logprob for lp in want_step.values()), reverse=True)
                if require_two_logprobs:
                    assert len(top) >= 2 and top[0] - top[1] > 1e-4, near_tie_message
                else:
                    assert top[0] - top[1] > 1e-4, near_tie_message
