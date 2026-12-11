"""
Profile vLLM in offline mode using settings comparable to compiler tests and writes 
profiles in profiles/qwen3.8-27b_<PLATFORM>_gpugraphs-<GPU_GRAPHS>_bs-<BATCH_SIZE>_in-<INPUT_LEN>_out-<OUTPUT_LEN>

Environment variables:
    PLATFORM: Target platform/architecture (e.g., rocm), just for naming the output directory.
    GPU_GRAPHS: Enable GPU graphs (0 or 1), 1 corresponds to the default in vLLM but 0 matches tests.

Example usage:
    PLATFORM=$(python -c 'import torch; print(torch.cuda.get_device_name(0))' | awk '{print $NF}') \
        GPU_GRAPHS=0 python profile_qwen38.py
"""

import os
import random
from pathlib import Path

MODEL = "Qwen/Qwen3.8-27B-FP8"
GPU_GRAPHS = os.environ.get("GPU_GRAPHS", "0") == "1"
PLATFORM = os.environ.get("PLATFORM")

BATCH_SIZE = 2  # Number of prompts and max concurrency
INPUT_LEN = 128
OUTPUT_LEN = 32
WARMUP_ITERS = 5

prefix = f"{PLATFORM}_" if PLATFORM else ""
OUT = Path(
    f"profiles/{prefix}{MODEL.split('/')[-1]}"
    f"_cudagraphs-{int(GPU_GRAPHS)}"
    f"_bs-{BATCH_SIZE}"
    f"_in-{INPUT_LEN}"
    f"_out-{OUTPUT_LEN}"
).resolve()

os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

# Compiler traces and cache configuration.
# These need to be set before importing torch/vllm.
os.environ["TORCH_TRACE"] = str(OUT / "torch_trace")
os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"
os.environ["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"

# Track relationships between FX nodes and generated kernels.
os.environ["INDUCTOR_PROVENANCE"] = "1"
os.environ["TORCHINDUCTOR_UNIQUE_KERNEL_NAMES"] = "1"
os.environ["TORCHINDUCTOR_PROVENANCE_PROFILER_MARKERS"] = "1"

from vllm import LLM, SamplingParams
from vllm.config.compilation import (
    CompilationConfig,
    CompilationMode,
    CUDAGraphMode,
)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    compilation_config = CompilationConfig(
        mode=CompilationMode.DYNAMO_TRACE_ONCE,
        backend="inductor",
        cudagraph_mode=(
            CUDAGraphMode.FULL_DECODE_ONLY  # default for this mode
            if GPU_GRAPHS
            else CUDAGraphMode.NONE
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
            "torch_profiler_dir": str(OUT / "profile"),
            "torch_profiler_use_gzip": True,
            "torch_profiler_dump_cuda_time_total": False,
        },
        max_model_len=4096,
        kv_cache_memory_bytes=2 * 1024**3,
        max_num_seqs=BATCH_SIZE,
    )

    rng = random.Random(0)
    prompts = [
        {"prompt_token_ids": [rng.randint(1000, 10000) for _ in range(INPUT_LEN)]}
        for _ in range(BATCH_SIZE)
    ]

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=OUTPUT_LEN,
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
    for _ in range(WARMUP_ITERS):
        generate()

    # Profile single batch
    llm.start_profile()
    try:
        generate()
    finally:
        llm.stop_profile()


if __name__ == "__main__":
    main()
