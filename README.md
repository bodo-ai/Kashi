# Kashi

**Exploring how AI and compiler techniques can be combined to optimize AI inference.**

Kashi is an experimental compiler project exploring the combination of agentic AI and advanced compiler optimizations. Kashi is built on [PyTorch](https://pytorch.org/), [MLIR](https://mlir.llvm.org/), and [IREE](https://iree.dev/), with an initial focus on optimizing LLM inference within [vLLM](https://github.com/vllm-project/vllm).

A central goal is to enable AI to make optimization decisions within a compiler infrastructure that preserves program correctness.

Our approach is centered around:

- **Compiler transformations:** Developing robust program representations, analyses, and semantics-preserving transformations.
- **AI-guided optimization:** Using AI to explore optimization spaces through compiler transformations, cost models, and performance feedback, rather than generating programs from scratch.
- **Hardware-aware optimization:** Exploring operator fusion, kernel selection, generation, and tuning across hardware architectures.
- **Leveraging existing infrastructure:** Building on the open-source compiler and inference ecosystem.

## Current status

Kashi is in early development, with the initial focus on establishing the compiler infrastructure for AI-guided optimization. Current capabilities include:

- Importing PyTorch FX graphs into MLIR, applying transformations, and reconstructing executable graphs.
- Compilation and execution using IREE on CPU, NVIDIA CUDA, and AMD ROCm.
- End-to-end vLLM integration, correctness testing, and performance profiling.

## Getting started

Install [Pixi 0.86.0 or newer](https://pixi.sh/latest/installation/) and clone the repository:

```sh
git clone https://github.com/bodo-ai/Kashi.git
cd Kashi
pixi install --locked
```

See the [Getting Started guide](docs/getting-started.md) for platform requirements and an end-to-end example of running Kashi with vLLM.

See the [Architecture & compilation pipeline guide](docs/architecture_guide.md) for how Kashi partitions FX graphs, compiles regions with IREE, and launches kernels.

## Documentation

| Document | Description |
|---|---|
| [Getting Started](docs/getting-started.md) | Installation, configuration, and running Kashi. |
| [Development](docs/development.md) | Building, testing, profiling, and contributing to Kashi. |
