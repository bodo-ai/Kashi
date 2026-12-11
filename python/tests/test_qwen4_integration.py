"""Run Qwen4's plain GDN, n-gram GDN, and sparse-attention blocks in vLLM."""

import shutil
from unittest.mock import patch

import gpu_test_utils
import pytest
from backend_spy import VLLM_BACKEND
from conftest import TEST_MODELS_DIR
from gpu_test_utils import GPU_MEMORY_UTILIZATION
from vllm_test_utils import assert_outputs_match, generate, vllm_test_environment

pytestmark = pytest.mark.integration

# Qwen4 keeps 512 compressed groups of four tokens. The long request reaches
# a 513th complete group during prefill, so QSA must discard a visible group.
_PROMPTS = [
    {"prompt_token_ids": [2, 3, 4, 5, 6]},
    {"prompt_token_ids": [10 + i % 100 for i in range(2053)]},
]
_MAX_TOKENS = 4


def _allow_stateful_graph_breaks(monkeypatch, executions):
    """Keep vLLM's stateful kernels eager and record compiled block execution."""
    import torch
    from vllm.compilation.wrapper import compile_model_with_stock_torch
    from vllm.forward_context import get_forward_context
    from vllm.models.qwen4_exp.common.ngram_embedding import (
        Qwen4ExpPLEPinnedHostEmbedding,
    )
    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import _resolve_layer_name
    from vllm.v1.worker.gpu import model_runner

    # vLLM's eager breaks handle CUDA graph capture, not Dynamo capture. Keep
    # the real pinned-memory lookup and stream synchronization outside FX.
    for name in ("start_prefetch", "_finalize_prefetch"):
        method = getattr(Qwen4ExpPLEPinnedHostEmbedding, name)
        monkeypatch.setattr(
            Qwen4ExpPLEPinnedHostEmbedding, name, torch.compiler.disable(method)
        )
    # Short convolution also routes by live request metadata and mutates the
    # layer's cache in place. QSA likewise owns the sparse index and K/V cache.
    monkeypatch.setattr(
        Qwen4ExpPLELayer,
        "_short_conv",
        torch.compiler.disable(Qwen4ExpPLELayer._short_conv),
    )
    run_qsa = Qwen4ExpQSAAttention._run_qsa

    @torch.compiler.disable
    def run_qsa_eager(self, *args):
        run_qsa(self, *args)
        context = get_forward_context()
        if context.batch_descriptor and context.attn_metadata:
            executions.add((context.batch_descriptor.num_tokens, "QSA attention"))

    monkeypatch.setattr(Qwen4ExpQSAAttention, "_run_qsa", run_qsa_eager)

    def compile_model(model, vllm_config):
        # Evaluate the real cached platform query after the worker selects its
        # device, then expose its result to Dynamo as a traceable constant.
        supports_pdl = current_platform.is_arch_support_pdl()

        def is_arch_support_pdl():
            return supports_pdl

        monkeypatch.setattr(
            current_platform, "is_arch_support_pdl", is_arch_support_pdl
        )
        torch_compile = model.compile
        layers = model.model.layers
        block_weights = {
            id(layers[1].ple.norm_key.weight): "layer 1 PLE gate",
            id(layers[2].self_attn.qkv_proj.weight): "layer 3 QSA projection",
        }
        gdn_blocks = {layers[i].linear_attn.prefix: f"layer {i} GDN" for i in (0, 1)}
        gdn_ops = (
            torch.ops.vllm.qwen_gdn_attention_core,
            torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed,
        )

        def compile_with_breaks(*args, **kwargs):
            kwargs["fullgraph"] = False
            backend = kwargs["backend"]

            def record_block_execution(gm, example_inputs):
                compiled = backend(gm, example_inputs)
                gdn_names = [
                    node.kwargs["layer_name"]
                    for node in gm.graph.nodes
                    if node.op == "call_function"
                    and (
                        node.target in gdn_ops
                        or getattr(node.target, "overloadpacket", None) in gdn_ops
                    )
                ]
                positions = {
                    arg: i
                    for i, arg in enumerate(gm.graph.find_nodes(op="placeholder"))
                }

                def run(*inputs):
                    result = compiled(*inputs)
                    batch = get_forward_context().batch_descriptor
                    if batch is not None:
                        # Dynamo lifts these weights to FX inputs, including
                        # in resumed graphs that have no input_ids placeholder.
                        for value in inputs:
                            block = block_weights.get(id(value))
                            if block is not None:
                                executions.add((batch.num_tokens, block))
                        for name in gdn_names:
                            if isinstance(name, torch.fx.Node):
                                if name.op == "placeholder":
                                    name = inputs[positions[name]]
                                else:
                                    assert name.op == "get_attr"
                                    name = getattr(gm, name.target)
                            block = gdn_blocks[_resolve_layer_name(name)]
                            executions.add((batch.num_tokens, block))
                    return result

                return run

            kwargs["backend"] = record_block_execution
            return torch_compile(*args, **kwargs)

        # Keep the stock helper's backend setup, stride patch, and accounting.
        with patch.object(model, "compile", compile_with_breaks):
            compile_model_with_stock_torch(model, vllm_config)

        weight = model.model.layers[1].ple.ple_embedding.ngram_embedding.weight
        assert weight.device.type == "cpu" and weight.is_pinned()

    monkeypatch.setattr(model_runner, "compile_model_with_stock_torch", compile_model)


@gpu_test_utils.cuda_gpu_required
def test_qwen4_matches_uncompiled_generation(tmp_path, monkeypatch, vllm_device):
    """Kashi must execute both prefill and decode and match the eager engine."""
    gpu_test_utils.require_gpu(
        vllm_device, min_free_bytes=3 * 1024**3, min_cuda_major=8
    )

    from vllm.config import (
        CompilationConfig,
        CompilationMode,
        CUDAGraphMode,
        EngramConfig,
    )

    # The pinned vLLM wheel exposes the implementation used by Qwen4 under
    # its original Qwen4Exp name. Omit original layer 2; original layer 3
    # becomes fixture layer 2. PLE's one-based layer ID stays 2.
    shutil.copyfile(
        TEST_MODELS_DIR / "qwen4_35b_a3b_config.json", tmp_path / "config.json"
    )

    def run(mode, *, before_generate=None, **options):
        return generate(
            tmp_path,
            CompilationConfig(mode=mode, cudagraph_mode=CUDAGraphMode.NONE, **options),
            _PROMPTS,
            weight_seed=42,
            weight_scale=0.02,
            weights_preinitialized=True,
            dtype="bfloat16",
            gpu_device=vllm_device,
            engine_options={
                "max_model_len": 2080,
                "max_num_batched_tokens": 2080,
                "max_num_seqs": 2,
                "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
                "enable_chunked_prefill": False,
                "enable_prefix_caching": False,
                "async_scheduling": False,
                "seed": 42,
                "engram_config": EngramConfig(cpu_offload=True),
                # Keep a first test run independent of FlashInfer C++ JIT builds.
                "moe_backend": "triton",
                "gdn_prefill_backend": "triton",
                "kernel_config": {"enable_flashinfer_autotune": False},
            },
            sampling_options={
                "max_tokens": _MAX_TOKENS,
                "temperature": 0,
                "logprobs": 5,
                "ignore_eos": True,
            },
            generation_options={"use_tqdm": False},
            before_generate=before_generate,
        )

    # vLLM's sampler warmup can compile FlashInfer even for greedy requests.
    # Sampling is not under test; use the native path on a cold cache as well.
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "0")
    # vLLM otherwise resets STOCK_TORCH_COMPILE to NONE for Qwen4, even
    # when cudagraph_mode is already NONE.
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    with vllm_test_environment(
        monkeypatch, cpu_cache_space=None, offline=True, clear_after=True
    ):
        expected = run(CompilationMode.NONE)
        executions = set()
        with monkeypatch.context() as capture_patch:
            _allow_stateful_graph_breaks(capture_patch, executions)
            actual = run(
                CompilationMode.STOCK_TORCH_COMPILE,
                backend=VLLM_BACKEND,
                before_generate=executions.clear,
            )
        prefill_tokens = sum(len(prompt["prompt_token_ids"]) for prompt in _PROMPTS)
        for tokens in (prefill_tokens, len(_PROMPTS)):
            missing = {
                "layer 0 GDN",
                "layer 1 GDN",
                "layer 1 PLE gate",
                "layer 3 QSA projection",
                "QSA attention",
            } - {block for count, block in executions if count == tokens}
            assert not missing, (
                f"Missing blocks at {tokens} tokens: {missing}; {executions}"
            )

    assert_outputs_match(
        actual,
        expected,
        num_prompts=len(_PROMPTS),
        max_tokens=_MAX_TOKENS,
        check_logprob_length=True,
        check_finite=True,
        atol=1e-5,
        rtol=1e-4,
    )
