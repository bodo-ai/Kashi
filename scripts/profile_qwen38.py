"""
Profile vLLM in offline mode on a single batch of prompts using settings comparable to compiler tests.

Profiles are written to:
    profiles/<PLATFORM>_<BACKEND>_<MODEL>_cudagraphs-<CUDA_GRAPH_MODE>_bs-<BATCH_SIZE>_in-<INPUT_LEN>_out-<OUTPUT_LEN>
An un-profiled benchmark is run after warmup, before profiling; results are written to:
    profiles/timings.csv

Example usage:
    python profile_qwen38.py --platform MI350x --use-kashi
"""

import argparse
import os
import random
import subprocess
import sys
import time
from pathlib import Path

MODEL = "Qwen/Qwen3.8-27B-FP8"
PROFILE_DIR = "profiles"


def _default_fp8_gemm_backend():
    # Torch reads TORCH_TRACE at import, but its path depends on this choice.
    probe = (
        "import torch\n"
        "if torch.version.hip and torch.cuda.is_available():\n"
        "    print(torch.cuda.get_device_properties(0).gcnArchName)"
    )
    arch = subprocess.check_output([sys.executable, "-c", probe], text=True).strip()
    # MI325X reports gfx942 with feature suffixes, even with a generic device name.
    return "aiter" if arch.partition(":")[0] == "gfx942" else "auto"


def parse_args():
    """Return profiling options with the FP8 GEMM backend resolved for this GPU."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--platform",
        type=str,
        default=None,
        help="Target platform/architecture, used for output directory naming.",
    )
    parser.add_argument(
        "--cuda-graph-mode",
        type=str,
        choices=["default", "decode_only", "none"],
        default="default",
        help="GPU graph mode: default lets vLLM choose, "
        "decode_only uses FULL_DECODE_ONLY, and none disables GPU graphs.",
    )
    backend_group = parser.add_mutually_exclusive_group()
    backend_group.add_argument(
        "--use-kashi",
        action="store_true",
        help="Use the Kashi IREE backend instead of Inductor.",
    )
    backend_group.add_argument(
        "--use-eager-vllm",
        action="store_true",
        help="Use vLLM's native model implementation with breakable CUDA graphs.",
    )
    parser.add_argument(
        "--decompose-custom-ops",
        action="store_true",
        help="Decompose custom vLLM ops (e.g. mrope) during FX import.",
    )
    parser.add_argument(
        "--fp8-gemm-backend",
        choices=["auto", "triton", "aiter"],
        help="Default: AITER on ROCm gfx942, vLLM selection elsewhere. "
        "Use auto for vLLM selection on any GPU, or force triton or aiter.",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=32)
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--benchmark-iters", type=int, default=3)
    parser.add_argument(
        "--timings-file",
        type=str,
        default=f"{PROFILE_DIR}/timings.csv",
        help="File to save timing results.",
    )

    args = parser.parse_args()
    if args.fp8_gemm_backend is None:
        args.fp8_gemm_backend = _default_fp8_gemm_backend()
    return args


def main():
    args = parse_args()

    prefix = f"{args.platform}_" if args.platform else ""
    if args.use_kashi:
        backend_name = f"kashi-decompose-custom-ops-{int(args.decompose_custom_ops)}"
    elif args.use_eager_vllm:
        backend_name = "vllm-eager"
    else:
        backend_name = "vllm-inductor"
    if args.fp8_gemm_backend != "auto":
        backend_name += f"_fp8-gemm-{args.fp8_gemm_backend}"

    out = Path(
        f"{PROFILE_DIR}/{prefix}{backend_name}_{MODEL.split('/')[-1]}"
        f"_cudagraphs-{args.cuda_graph_mode}"
        f"_bs-{args.batch_size}"
        f"_in-{args.input_len}"
        f"_out-{args.output_len}"
    ).resolve()

    out.mkdir(parents=True, exist_ok=True)

    # These environment variables must be set before importing torch/vllm.
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1" if args.use_eager_vllm else "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    # Compiler traces and cache configuration.
    os.environ["TORCH_TRACE"] = str(out / "torch_trace")
    os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"
    os.environ["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"

    # Track relationships between FX nodes and generated kernels.
    os.environ["INDUCTOR_PROVENANCE"] = "1"
    os.environ["TORCHINDUCTOR_UNIQUE_KERNEL_NAMES"] = "1"
    os.environ["TORCHINDUCTOR_PROVENANCE_PROFILER_MARKERS"] = "1"

    from kashi.vllm_config import configure_fp8_gemm

    kernel_options = configure_fp8_gemm(args.fp8_gemm_backend)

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
                decompose_custom_ops=args.decompose_custom_ops,
            )

            return result.graph.forward

        register_backend(iree_backend, name="kashi_iree")

    cudagraph_mode = {
        "default": None,
        "decode_only": CUDAGraphMode.FULL_DECODE_ONLY,
        "none": CUDAGraphMode.NONE,
    }[args.cuda_graph_mode]

    if args.use_eager_vllm:
        compilation_config = CompilationConfig(
            cudagraph_mode=cudagraph_mode,
        )
        model_class_overrides = {}

    else:
        compilation_config = CompilationConfig(
            mode=CompilationMode.DYNAMO_TRACE_ONCE,
            backend="kashi_iree" if args.use_kashi else "inductor",
            cudagraph_mode=cudagraph_mode,
        )

        model_class_overrides = {
            "Qwen3_5ForConditionalGeneration": (
                "vllm.model_executor.models.qwen3_5:Qwen3_5ForConditionalGeneration"
            ),
        }

    llm = LLM(
        model=MODEL,
        skip_tokenizer_init=True,
        language_model_only=True,
        tensor_parallel_size=1,
        enable_prefix_caching=False,
        compilation_config=compilation_config,
        **kernel_options,
        model_class_overrides=model_class_overrides,
        profiler_config={
            "profiler": "torch",
            "torch_profiler_dir": str(out / "profile"),
            "torch_profiler_use_gzip": True,
            "torch_profiler_dump_cuda_time_total": False,
            "torch_profiler_with_stack": False,
        },
        max_model_len=4096,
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

    # Benchmark
    times = []
    for i in range(args.benchmark_iters):
        t0 = time.perf_counter()
        generate()
        t1 = time.perf_counter()
        times.append(t1 - t0)
        print(f"generate() execution time (benchmark iter {i}): {t1 - t0:.4f} seconds")

    avg_time = sum(times) / args.benchmark_iters

    if args.timings_file:
        if not os.path.exists(args.timings_file):
            with open(args.timings_file, "w") as f:
                f.write(
                    "platform,backend_name,average_execution_time (s),n_iters,bs,input_len,output_len\n"
                )
        with open(args.timings_file, "a") as f:
            f.write(
                f"{args.platform},{backend_name},{avg_time:.4f},{args.benchmark_iters},{args.batch_size},{args.input_len},{args.output_len}\n"
            )

    # Profile single batch
    t0 = time.perf_counter()
    llm.start_profile()
    try:
        v0 = time.perf_counter()
        generate()
        v1 = time.perf_counter()
    finally:
        llm.stop_profile()
    t1 = time.perf_counter()
    print(f"generate() execution time (with profiling): {t1 - t0:.4f} seconds")
    print(f"generate() execution time (without profiling): {v1 - v0:.4f} seconds")


if __name__ == "__main__":
    main()
