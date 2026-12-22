# Architecture & compilation pipeline guide

This guide covers Kashi’s project structure, compilation stages, key abstractions, and environment configuration. It follows an FX graph from PyTorch capture to direct execution of IREE-generated kernels.

## Quick Reference

| Component | Description | Key File |
|---|---|---|
| **PyTorch backend** | Accepts a captured FX graph and returns a callable | `python/src/kashi/iree_backend.py` |
| **FX importer** | Records which source nodes produced MLIR values and decomposes operations| `python/src/kashi/importer.py` |
| **Partitioner** | Separates compilable segments | `cpp/lib/iree_partition.cpp` |
| **IREE compiler** | Compiles segments and writes artifacts | `cpp/lib/iree_compiler.cpp` |
| **Flow reassembly** | Converts compiled segments into FX graph builders | `python/src/kashi/iree_reassembly.py` |
| **Replacement plan** | Validates segment bindings and rewrites source FX | `python/src/kashi/iree_plan.py` |
| **Kernel dispatch** | Resolves compiled exports for direct execution | `python/src/kashi/iree_dispatch.py` |


## 1. Project structure

```text
Kashi/
├── python/src/kashi/
│   ├── decompose.py            # Custom operator decompositions
│   ├── importer.py             # FX -> MLIR
│   ├── iree_backend.py         # Compilation entry points and artifact management 
│   ├── iree_plan.py            # Graph rewrite planning
│   ├── iree_reassembly.py      # Flow -> FX
│   ├── iree_dispatch.py        # Shared dispatch machinery
│   ├── iree_cpu.py             # CPU dispatch
│   ├── iree_cuda.py            # NVIDIA PTX dispatch
│   └── iree_hip.py             # AMD HSACO dispatch
├── cpp/
│   ├── bindings/module.cpp     # Python interface to the compiler
│   ├── include/kashi/          # Headers
│   ├── lib/                    # Partitioning, compilation and kernel manifests
│   └── plugin/                 # MLIR transformations and IREE registration
├── specs/                      # Design specifications
└── docs/                       # Setup and development guides
```


## 2. Architecture

Rewrite compilable sections of an FX Graph while leaving unsupported operations untouched. Kashi keeps the prepared FX graph alongside the MLIR module. The partitioner tells the graph planner which nodes to replace and how to connect them, this means we don't need to round trip unsupported operations through MLIR and back. A compiler pass can change the number of MLIR operations within a compilable segment, but the partitioner identifies the FX nodes the segment replaces so the transformation is transparent to the original graph.The compiler produces a manifest describing compiled kernels and how to call them. The FX graph builder emits calls to those kernels. The runtime uses the manifest to validate arguments and launch kernels.

## 3. Compilation pipeline

### 3.1 High-level flow

```mermaid
flowchart TB
    prepare[Prepare] -->|Source FX graph| importFX[Import]
    importFX -->|Verified MLIR| partition[Partition]
    partition -->|Segment functions| compile[Compile]
    compile -->|Flow IR and kernel artifacts| reassemble[Reassemble]
    partition -->|Partitions and FX bindings| plan[Plan]
    reassemble -->|Segment handlers| plan
    plan -->|Replacement plan| apply[Apply]
    prepare -.->|Source FX graph| apply
    apply --> result([Executable FX graph])
```

### 3.2 Pipeline stages in detail

| Stage | What happens | Result |
|---|---|---|
| Prepare | Optionally decompose custom operations. For example, promote FP16/BF16 sigmoid computation to FP32 and cast back. | Source FX graph used for both import and planning |
| Import | Use IREE's FX Graph importer and associate MLIR operations with source node IDs and verify the module. | Verified MLIR |
| Partition | Outline compilable regions as functions. Record their source members and result bindings on driver calls. | `partitioned.mlir` |
| Compile | Lower segments with IREE and associate Flow exports with linked kernel entry points. | `flow.mlir`, `module.vmfb`, `kernel_manifest.json` and target images |
| Reassemble | Build handlers from Flow and preserve segment result types and aliases. | Graph builders keyed by segment symbol |
| Plan | Resolve partition operands and results to FX nodes, check signatures and choose insertion points. | Validated replacement plan |
| Apply | Walk source nodes in order, emit each region once, remap uses and lint the graph. | Executable `torch.fx.GraphModule` |

If partitioning produces **no segment functions**, Kashi copies the original graph with an empty plan. There is no Flow module, VMFB or kernel manifest to load.

### 3.3 Compilation flow

```python
import torch
from kashi.iree_backend import compile_iree_backend

model = torch.compile(torch.ops.aten.relu.default, backend=compile_iree_backend)
result = model(torch.randn(8))
```

Dynamo passes the captured graph and example inputs to `compile_iree_backend`. Kashi reads input metadata from the graph. The returned callable retains the temporary workspace while Dynamo owns it and executes the rewritten graph on each invocation.

For vLLM, use `backend="kashi.iree_backend.compile_iree_backend"` with `CompilationMode.DYNAMO_TRACE_ONCE`. See [Getting started](getting-started.md) for a complete configuration.

### 3.4 Direct compilation and artifact lifetime

Use `compile_iree_fx(gm, output_dir=...)` when inspecting a captured graph. Each invocation creates a unique `kashi-iree-*` subdirectory under the supplied directory. Unlike the Dynamo wrapper, this interface leaves artifact cleanup to the caller. Keep the files available while using the graph.


## 4. Key abstractions

### 4.1 Source IDs and region membership

Source IDs index nodes in the prepared graph, not the original Dynamo graph. A driver call’s `kashi.fx_members` lists the nodes it replaces. Result bindings specify which source value the returned value represents.

### 4.2 Replacement plan

| Source node entry | Action in `apply_plan()` |
|---|---|
| Absent | Copy the node with remapped inputs. |
| `None` | Skip the node. Its computation belongs to another entry or is dead. |
| `(symbol, inputs, outputs)` | Invoke the handler at this node and bind its results to the listed source outputs. |

### 4.3 Flow handlers and kernel dispatch

A handler runs during graph construction. It emits FX nodes for a compiled segment. At execution time, those nodes launch the generated kernels directly. The kernel manifest connects Flow export names to linked entry points.

## 5. Environment variables

| Variable | Purpose | When unset |
|---|---|---|
| `KASHI_IREE_EXECUTION` | Require `native`, `cuda` or `hip`. A mismatch raises an error. | Follow the selected device. |
| `IREE_CUDA_TARGET` | Override the NVIDIA architecture, e.g. `sm_80`. | Infer from the CUDA device. |
| `IREE_ROCM_TARGET` | Override the AMD architecture, e.g. `gfx942`. | Infer from the ROCm device. |

Explicit `cuda_target` or `rocm_target` arguments to `compile_iree_fx` take precedence and allow cross-compilation.

## 6. Target hardware

| Device | IREE target | Execution mode | Launch behavior |
|---|---|---|---|
| CPU | `llvm-cpu` | `native` | CPU library workgroups run synchronously on the calling thread. |
| NVIDIA GPU | `cuda` | `cuda` | PTX kernels launch on the current PyTorch stream. |
| AMD GPU | `rocm` | `hip` | HIP launches HSACO kernels on the current PyTorch stream. |

PyTorch exposes AMD devices through `torch.cuda` too. Kashi distinguishes ROCm builds using `torch.version.hip`. Kernel inputs must be contiguous and satisfy the generated binding alignment requirements.
