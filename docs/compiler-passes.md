# Compilation Pipeline Overview

This document describes how Kashi organizes and executes its MLIR optimization passes, the transformations they perform, and the reporting and testing mechanisms used to verify their behavior.

## Compilation Stages

After Kashi's FX importer converts an FX graph into an MLIR module, Kashi runs its optimization passes in two stages, separated by [graph partitioning](partitioning.md).

### Pre-partition

Passes operate on the imported module's `@main` function, which consists primarily of Torch IR. The goal is to reduce the number of segments created during partitioning and minimize the amount of data materialized across segment boundaries.

### Post-partition

Passes operate on the module containing the compiled segments produced by partitioning. The goal is to optimize individual segments, for example by fusing operations so that IREE can place them in a single dispatch.

Post-partition passes can run at different points in IREE's compilation pipeline, so the IR available to each pass depends on where it is scheduled. Currently, all post-partition optimization passes run after IREE's [Global Optimization Phase](https://iree.dev/reference/mlir-passes/GlobalOptimization) and before [Dispatch Creation](https://iree.dev/reference/mlir-passes/DispatchCreation/). At this point, computation is expressed primarily as Linalg operations on immutable tensors, with scalar arithmetic represented by `arith` and `math` ops inside `linalg.generic` bodies.

## Pipeline Invocation

The [compile()](../cpp/lib/iree_compiler.cpp) (public interface: `compileIree()`) function orchestrates the compilation pipeline:
1. Run the passes in `prePartitionOptimizations` on the imported Torch module.
2. Call `partitionInput()` to partition the optimized module into a driver module (`driver.mlir`) and a segments module (`partitioned.mlir`).
3. If any compiled segments were produced, `lowerWithCheckpoints()` runs [kashi-verify-segments](../cpp/plugin/registration.cpp) to verify that each function in the segments module is a public definition whose name begins with "segment_".
4. `lowerWithCheckpoints()` then lowers the segments module through IREE's compilation pipeline, invoking `postPartitionOptimizations` and emitting the compiled bytecode (`module.vmfb`).

## Optimization Pass Summary

Kashi implements the following pre-partition and post-partition optimization passes in [cpp/plugin](../cpp/plugin/).

### Pre-partition passes

- [**kashi-fold-inverse-views**](../cpp/plugin/fold_inverse_views.cpp): Remove pairs of views that provably restore the original tensor's shape and element order.
- [**kashi-eliminate-redundant-resize**](../cpp/plugin/redundant_resize.cpp): Remove redundant reshape, view, and slice operations and collapse chains of reshapes and views to read directly from the original tensor.
- [**kashi-fold-identity-dtype-casts**](../cpp/plugin/fold_identity_dtype_casts.cpp): Remove dtype conversions that provably return their inputs unchanged.
- [**kashi-sink-rotary-normalization**](../cpp/plugin/sink_rotary_normalization.cpp): Move normalization past rotary factor lookups to keep it in the same segment as RoPE, enabling whole-head RoPE fusion in a later pass.
- [**kashi-localize-index-generators**](../cpp/plugin/localize_index_generators.cpp): Clone constant-only integer and boolean computations into consuming segments to avoid transferring index and mask tensors across segment boundaries. The pass uses the partitioner's [tentative boundary checks](partitioning.md#boundary-rules) to predict where segments will begin and end.

### Post-partition passes

- [**kashi-fuse-whole-head-rope**](../cpp/plugin/fuse_whole_head_rope.cpp): Fuse all RMSNorm computations following the sum-of-squares reduction with RoPE into a single `linalg.generic` op to enable dispatch fusion with the reduction.
- [**kashi-fuse-sibling-epilogue**](../cpp/plugin/fuse_sibling_epilogue.cpp): Identify elementwise ops that share a common producer with a root op (a reduction or matmul) and merge them with the last op in the chain of single-use elementwise consumers following the root into a single `linalg.generic` op. This allows IREE to place the merged op and the root in the same dispatch. The canonical example is residual addition and RMSNorm.
- [**kashi-fuse-sibling-pointwise**](../cpp/plugin/fuse_sibling_pointwise.cpp): Fuse two elementwise ops that share an intermediate tensor and iteration domain into a single `linalg.generic` op. The canonical example is the sine and cosine cache lookups in RoPE.

### Optimization reporting and IR artifacts

Kashi's optimization passes inherit from [OptimizationPass](../cpp/plugin/optimization_pass.h), which provides optional application counting through `recordApplication()`. Passes should record an application whenever they successfully transform the IR (see [`FoldIdentityDtypeCasts::runOnOperation`](../cpp/plugin/fold_identity_dtype_casts.cpp) as an example).

When `KASHI_OPTIMIZATION_REPORT=1`, the compiler writes per-pass application counts to `optimization-counts.json` in the compilation artifact directory. The Python IREE backend also generates a human-readable `kashi-optimization-report-*.md` report in the current working directory.

The Python backend's [compile_iree_fx()](../python/src/kashi/iree_backend.py) retains intermediate IR at several points in the compilation pipeline and writes them to the compilation artifact directory specified by the `output_dir` parameter.

| Artifact | Contents |
|---|---|
| `torch_ir.mlir` | Imported Torch IR before pre-partition optimizations. |
| `driver.mlir` | Driver operations and segment calls after partitioning. |
| `partitioned.mlir` | Compiled segments after partitioning, before IREE lowering and post-partition passes. |
| `phases/module.flow.mlir` | IR after IREE's Flow phase, including dispatches. |
| `phases/module.stream.mlir` | IR after IREE's Stream phase. |
| `phases/module.executable-targets.mlir` | IR after target-specific executable lowering. |

## Relevant tests

- C++ unit tests in [cpp/tests/](../cpp/tests/) verify individual pass transformations in isolation. Test files generally share the corresponding implementation file's name.
- C++ integration tests in [iree_checkpoints.cpp](../cpp/tests/iree_checkpoints.cpp) verify pass placement and behavior within the compilation pipeline.
- Python integration tests in [test_iree_cpu_execution.py](../python/tests/test_iree_cpu_execution.py) and [test_iree_execution.py](../python/tests/test_iree_execution.py) verify numerical equivalence with eager PyTorch execution on CPU and GPU.
- End-to-end tests in [test_qwen38_integration.py](../python/tests/test_qwen38_integration.py) compare compiled and uncompiled model inference.