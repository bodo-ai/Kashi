"""
Profile vLLM in offline mode on a single batch of prompts using settings comparable to compiler tests.

Profiles are written to:
    profiles/<PLATFORM>_<BACKEND>_<MODEL>_cudagraphs-<GPU_GRAPHS>_bs-<BATCH_SIZE>_in-<INPUT_LEN>_out-<OUTPUT_LEN>

Example usage:
    python profile_qwen38.py --platform MI350x --use-kashi
"""

import argparse
import os
import random
from pathlib import Path

MODEL = "Qwen/Qwen3.8-27B-FP8"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--platform",
        type=str,
        default=None,
        help="Target platform/architecture, used for output directory naming.",
    )
    parser.add_argument(
        "--gpu-graphs",
        action="store_true",
        help="Enable GPU graphs i.e. `cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY` (disabled by default). "
        "--gpu-graphs matches vLLM defaults, while omitting it matches what is currently supported by the Iree/Kashi backend.",
    )
    parser.add_argument(
        "--use-kashi",
        action="store_true",
        help="Use the Kashi IREE backend instead of Inductor.",
    )
    parser.add_argument(
        "--iree-backend",
        type=str,
        default="default",
        help="IREE backend execution mode. If not supplied, it will use the environment variable KASHI_IREE_EXECUTION",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=32)
    parser.add_argument("--warmup-iters", type=int, default=5)

    return parser.parse_args()


def main():
    args = parse_args()

    prefix = f"{args.platform}_" if args.platform else ""
    iree_backend_str = (
        args.iree_backend
        if args.iree_backend != "default"
        else os.environ.get("KASHI_IREE_EXECUTION", "default")
    )
    backend_prefix = (
        f"kashi-iree-backend-{iree_backend_str}_" if args.use_kashi else "vllm_"
    )

    out = Path(
        f"profiles/{prefix}{backend_prefix}{MODEL.split('/')[-1]}"
        f"_cudagraphs-{int(args.gpu_graphs)}"
        f"_bs-{args.batch_size}"
        f"_in-{args.input_len}"
        f"_out-{args.output_len}"
    ).resolve()

    out.mkdir(parents=True, exist_ok=True)

    # These environment variables must be set before importing torch/vllm.
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    # Compiler traces and cache configuration.
    os.environ["TORCH_TRACE"] = str(out / "torch_trace")
    os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"
    os.environ["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"

    # Track relationships between FX nodes and generated kernels.
    os.environ["INDUCTOR_PROVENANCE"] = "1"
    os.environ["TORCHINDUCTOR_UNIQUE_KERNEL_NAMES"] = "1"
    os.environ["TORCHINDUCTOR_PROVENANCE_PROFILER_MARKERS"] = "1"

    # Configure Kashi IREE execution mode.
    if args.use_kashi:
        os.environ["KASHI_IREE_EXECUTION"] = args.iree_backend

    from vllm import LLM, SamplingParams
    from vllm.config.compilation import (
        CompilationConfig,
        CompilationMode,
        CUDAGraphMode,
    )

    if args.use_kashi:
        from torch._dynamo import register_backend

        def iree_backend(gm, example_inputs):
            from kashi.iree_backend import compile_iree_fx

            result = compile_iree_fx(
                gm,
                output_dir=out / "iree_artifacts",
            )

            return result.graph.forward

        register_backend(iree_backend, name="kashi_iree")

    compilation_config = CompilationConfig(
        mode=CompilationMode.DYNAMO_TRACE_ONCE,
        backend="kashi_iree" if args.use_kashi else "inductor",
        cudagraph_mode=(
            CUDAGraphMode.FULL_DECODE_ONLY if args.gpu_graphs else CUDAGraphMode.NONE
        ),
    )

    llm = LLM(
        model=MODEL,
        skip_tokenizer_init=True,
        language_model_only=True,
        tensor_parallel_size=1,
        enable_prefix_caching=False,
        compilation_config=compilation_config,
        model_class_overrides={
            "Qwen3_5ForConditionalGeneration": (
                "vllm.model_executor.models.qwen3_5:Qwen3_5ForConditionalGeneration"
            ),
        },
        profiler_config={
            "profiler": "torch",
            "torch_profiler_dir": str(out / "profile"),
            "torch_profiler_use_gzip": True,
            "torch_profiler_dump_cuda_time_total": False,
        },
        max_model_len=4096,
        kv_cache_memory_bytes=2 * 1024**3,
        max_num_seqs=args.batch_size,
    )

    rng = random.Random(0)
    prompts = [
        {"prompt_token_ids": [rng.randint(1000, 10000) for _ in range(args.input_len)]}
        for _ in range(args.batch_size)
    ]

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.output_len,
        ignore_eos=True,
        detokenize=False,
    )

    def generate():
        return llm.generate(
            prompts,
            sampling_params,
            use_tqdm=False,
        )

    # Warmup
    for _ in range(args.warmup_iters):
        generate()

    # Profile single batch
    llm.start_profile()
    try:
        generate()
    finally:
        llm.stop_profile()


if __name__ == "__main__":
    main()
