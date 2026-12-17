# Getting Started

This guide covers installing Kashi and running LLM inference with vLLM using Kashi's IREE compilation backend.

## Installation

Install [Pixi 0.86.0 or newer](https://pixi.sh/latest/installation/), clone the repository, and install the development environment:

```sh
git clone https://github.com/bodo-ai/Kashi.git
cd Kashi
pixi install --locked
```

Pixi automatically selects the appropriate environment for the host platform, with support for Linux (CPU, NVIDIA CUDA, and AMD ROCm) and macOS on Apple silicon (CPU).

Verify the installation:

```sh
pixi run python -c 'import kashi._native'
```

See the [Development guide](development.md#development-environment) for platform requirements, dependency versions, and build configuration.

## Running inference with vLLM

The following example runs Qwen3.8-27B-FP8 using vLLM with Kashi's IREE compilation backend. It requires a supported NVIDIA or AMD GPU with sufficient memory to load the model.

Create a file named `example.py`:

```python
import os

os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
os.environ["VLLM_USE_AOT_COMPILE"] = "0"

from vllm import LLM, SamplingParams
from vllm.config.compilation import (
    CompilationConfig,
    CompilationMode,
)

llm = LLM(
    model="Qwen/Qwen3.8-27B-FP8",
    language_model_only=True,
    tensor_parallel_size=1,
    enable_prefix_caching=False,
    max_model_len=4096,
    compilation_config=CompilationConfig(
        mode=CompilationMode.DYNAMO_TRACE_ONCE,
        backend="kashi.iree_backend.compile_iree_backend",
    ),
    model_class_overrides={
        "Qwen3_5ForConditionalGeneration": (
            "vllm.model_executor.models.qwen3_5:"
            "Qwen3_5ForConditionalGeneration"
        ),
    },
)

prompts = [
    "Explain how a compiler optimizes a program.",
    "What is the purpose of an intermediate representation?",
]

outputs = llm.generate(
    prompts,
    SamplingParams(temperature=0.0, max_tokens=128),
)

for output in outputs:
    print(f"Prompt: {output.prompt}")
    print(f"Generated text: {output.outputs[0].text}")
```

Run the example from the repository root:

```sh
pixi run python example.py
```

Kashi imports the FX graphs captured by PyTorch into MLIR, compiles supported graph segments using IREE, and reconstructs an executable graph that combines IREE-generated kernels with existing PyTorch and vLLM operations.

To compare against TorchInductor, set `backend="inductor"` in the compilation configuration.

## Hardware configuration

The IREE backend automatically selects an execution mode and compilation target based on the device.

The compilation target can be overridden using the following environment variables:

- `IREE_CUDA_TARGET`: NVIDIA GPU architecture.
- `IREE_ROCM_TARGET`: AMD GPU architecture.

For NVIDIA architectures not yet supported by IREE's compiler, a compatible older compilation target may be required. For example, on a B200:

```sh
IREE_CUDA_TARGET=sm_89 pixi run python example.py
```

See [IREE Execution Backend](development.md#iree-execution-backend) for additional configuration options and limitations.