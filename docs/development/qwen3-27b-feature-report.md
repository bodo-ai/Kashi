# Qwen3.8-27B Support Compared with Qwen3-0.6B

## Target and test scope

The repository's 27B target is [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8), the model used by the Runpod benchmark. The offline test configuration is based on revision `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`. It retains the published 5,120-wide hidden state, 17,408-wide feed-forward network, 248,320-token vocabulary, attention dimensions, and FP8 configuration, while reducing the text model to one gated DeltaNet layer and one full-attention layer.

As in the existing Qwen3-0.6B integration tests, the model uses deterministic dummy weights, fixed token IDs, and text-only vLLM inference. The existing 0.6B fixture is a smaller one-layer, 128-wide configuration, not the full 0.6B checkpoint. No pretrained checkpoint accuracy is tested.

## Features and changes

| 27B feature absent from the existing 0.6B test | Repository support added or exercised |
| --- | --- |
| BF16 Gemma-style RMS normalization computes with `1 + weight` in FP32. | The importer normalizes `Tensor.float()` to the corresponding ATen dtype conversion. |
| Gated DeltaNet uses a zero-initialized output, contiguous gate vectors, and flattened head outputs. Its convolution and recurrent caches are owned by vLLM. | The importer normalizes `torch.zeros`, `Tensor.contiguous`, and `Tensor.flatten`. IREE partitioning retains zero allocation in the PyTorch driver so the custom GDN operation can mutate the original buffer. Existing custom-operation handling preserves GDN calls and their ordering; Kashi does not replace the GDN implementation. |
| Block FP8 projections use dynamic activation quantization and 128×128 weight scales. CUDA kernels consume transposed weights and permuted scale buffers. | The importer handles `Tensor.permute` and the `aten.numpy_T` overload packet. The rebuilder decodes PyTorch memory-format values for `contiguous`. Existing vLLM FP8 quantization and scaled-matmul custom operations remain driver boundaries; they are not new Kashi kernels. |
| The target uses untied embedding and LM-head matrices and block-FP8 weights/scales. | Test initialization assigns distinct deterministic weights to each layer, sets positive scales, and initializes the large embeddings and head before vLLM converts them into kernel-specific formats. |

## Parity checks and precision

`python/tests/test_qwen38_integration.py` compares separate compiled and uncompiled vLLM engines with the same seeded weights and fixed token prefixes during prefill and decode. It compares finite, full-vocabulary log-probabilities captured before sampling, rather than requiring identical autoregressive token choices. Fixing the prefixes prevents one changed token from making later comparisons use different contexts. CPU coverage includes the BF16 base architecture and, when supported, block-FP8; the CPU FP8 block kernel requires AMX and its compiled FP8 operation.

The direct CUDA/HIP FP8 cases disable activation/quantization fusion in the actual MLP down projections for both engines. This exposes the real SiLU operations while preserving FP8 projections, downstream activation quantization, and vLLM's hardware-selected GEMM implementation, including Marlin on older CUDA GPUs. Decomposition-enabled cases require those supported operations to be rewritten, retain the FP8 and hybrid-attention checks, and require real compiled launches during generation.

FX comparisons use `rtol=1e-4`, `atol=1e-5`. The direct BF16/FP8 comparisons use bounded full-vocabulary errors with `rtol=2e-2`, `atol=2e-2`, allowing intermediate rounding to differ without accepting nonfinite scores. PyTorch's BF16 reduction setting and IREE's accumulation policy remain unchanged; enabling a test variant does not imply matching reduction trees or bitwise-identical results.

The GPU test requires at least 7 GiB free and enough space for vLLM's 80% memory budget plus a 256 MiB child-context reserve. GPU tests share the session-selected visible device and run in the pytest process. CPU tests require a CPU vLLM wheel and at least 10 GiB available memory, accounting for the process's cgroup-v2 limits and their ancestors; the CPU FP8 case additionally requires AMX and vLLM's FP8 op. Hardware-dependent cases are explicitly skipped when those resources are absent.

## Coverage limits

The reduced model exercises one GDN layer and one full-attention layer, not all 64 layers or pretrained checkpoint accuracy. Vision/video processing and speculative multi-token prediction are not exercised by these text-only tests. CPU-only runs do not establish GPU execution correctness, and simulation does not establish physical AMD correctness. Decomposition coverage uses an explicitly unfused activation path and does not claim that fused activation/quantization operators are decomposed.
