# Sibling epilogue fusion

**Status:** Draft

## Intent

Let IREE compile a reduction-like (reduction or matmul) and an elementwise sibling that reads the reduction's input as one dispatch. The pass merges the sibling into the last op after the reduction-like op, which then has more than one output. IREE's existing fusion rules then put the whole chain in one dispatch. Arithmetic and rounding are unchanged.

The motivating case is the residual add + RMSNorm from vLLM's `_C::fused_add_rms_norm`. It currently compiles to two dispatches:

```python
s      = f32(x) + f32(residual)
resid  = bf16(s)                                     # sibling: its own dispatch
var    = mean(s * s)                                 # reduction root
normed = bf16(s * rsqrt(var + eps) * (1 + w))        # tail of the epilogue
```

IREE builds each dispatch around a root and walks forward from it to add consumers. `resid` branches off before the root, so the walk never reaches it and it becomes a separate dispatch. That costs an extra launch and an extra read of `x` and `residual` for every residual add + norm in the model.

## Approach

Merge the sibling into the **tail**, the last op after the root:

```python
s      = f32(x) + f32(residual)
var    = mean(s * s)                                 # root
normed, resid = (                                    # one op, two outputs
    bf16(s * rsqrt(var + eps) * (1 + w)),
    bf16(s),
)
```

The tail is now a consumer of the root, so IREE adds it to the root's dispatch.

Merge into the tail, not into the first op after the root. Giving an op in the middle of the chain a second user stops IREE's consumer walk at that op, because the walk only adds an op's consumer when that op has exactly one user.

Alternatives considered:
- **Calling vLLM's own kernel.** This blocks IREE fusion with neighboring ops and needs a kernel per backend (not for this model; vLLM uses Inductor to perform this fusion).
- **A torch-level rewrite.** Aten ops can't express one op with two outputs.
- **Forming the dispatch region by hand.** This risks GPU code generation failures.

## Placement

Register `kashi-fuse-sibling-epilogue` in the Kashi IREE plugin. Run it from a new `Phase::GlobalOptimization` case in `checkpointPasses()` in [`iree_compiler.cpp`](../cpp/lib/iree_compiler.cpp), on every backend. At this point IREE has lowered the segment to linalg but has not formed dispatches. Each elementwise step is still a separate op.

## Rewrite contract

Operate on ops outside dispatch regions, within one block. Leave anything that doesn't match unchanged.

- **Root:** an op with a reduction loop.
- **Shared value `s`:** a value the root depends on.
- **Tail:** the last op of the single-user, all-parallel chain that starts at the root. Its results must leave the computation (for example as segment outputs) rather than feed another linalg op. Otherwise, in LayerNorm-shaped IR, the "tail" of the first reduction would be an op that feeds the second reduction.
- **Sibling:** an all-parallel op that reads `s` and does not depend on the root.

Merge the sibling into the tail when all of these hold:

1. Both ops loop over exactly the shape of `s`. An op that reads or produces a value through an identity indexing map loops over exactly that value's shape, so prove this from how the ops are connected, never from matching `?` in types:
   - The sibling reads `s` through an identity map.
   - The tail reaches `s` by walking back through `linalg.generic` ops, following only inputs read through an identity map and results produced through one.

   For example, if the root is a matmul of an `n × k` value, a sibling that reads that value loops over `n × k` but the tail loops over `n × m`. The walk stops at the matmul, so they are not merged.
2. Neither op depends on the other. The sibling's inputs are available at the tail.
3. Every user of the sibling comes after the tail, or is an IREE compute-barrier marker on the sibling's result whose own users all come after the tail. Move such markers to after the merged op.
4. The merged op stays within IREE's dispatch operand limit.

The merged op is placed at the tail's position. It takes the inputs of both ops and produces the tail's outputs followed by the sibling's. No arithmetic is changed or reordered.

The pass needs a doc comment with a before/after example. Per [AGENTS.md](../AGENTS.md), a human author writes it.

## Open questions

1. **Which code-generation strategy IREE picks on gfx942 for the merged dispatch.** This can be checked without a GPU, using a build that includes the ROCm backend.
2. **Whether the pass should also run inside existing dispatch regions.** It isn't needed for the motivating case.

## Acceptance

- **Native tests:**
  - **Positive cases:** the motivating case, a sibling with a broadcast input, and two siblings merged into one tail.
  - **Negative cases (IR unchanged):** a sibling that depends on the root, a sibling used before the tail, a sibling shaped like a matmul input rather than the tail, and an op inside a dispatch region.
- **CPU integration test:** the motivating case compiles to one dispatch instead of two across several batch sizes. `resid` matches eager PyTorch bit for bit. `normed` matches within bf16 tolerances, because IREE sums the row in a different order than PyTorch.
- **GPU validation on MI325X:** one dispatch in the profile, and the change in decode latency measured.
