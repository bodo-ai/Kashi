---
name: documenting-code-changes
description: Use when implementation or refactoring is finished and changed code is ready for its documentation pass before final verification, completion, or handoff, or when a code-documentation review is explicitly requested.
---

# Documenting Code Changes

Run a focused documentation pass after implementation, before final verification
and completion. The core principle is that a competent software engineer should
understand the changed code without prior knowledge of AI inference internals.

Load this skill for that pass, not at task startup or on every prompt. Read-only
questions without code changes do not require an automatic documentation pass.

## Run the Pass

1. Review the code changed for this task and directly affected documentation.
   Keep the scope local; this is not a repository-wide comment rewrite.
2. At each nontrivial implementation site, fill these required review slots:
   **problem and reason**, **terms and inputs/outputs**, and **safety assumptions
   and failure modes**. For a compiler pass or FX graph transformation, also
   include **before and after IR** at the main implementation site, with shape
   operands and example dimensions explained. Prose alone is not that artifact.
3. Apply the standards below. Preserve useful comments, correct stale ones, and
   add public-function/class docstrings covering purpose, parameters, results,
   and important behavior. For GPU code, explain indexing, layouts, and required
   synchronization. Reference a central specification for shared policy while
   retaining enough local explanation to understand the implementation.
4. Finish comment/doc edits before running the repository's scoped final checks.
   Keep runtime behavior unchanged during this pass. Documentation-only edits do
   not justify a full build or test suite. Briefly report what was reviewed or
   clarified and the checks actually run; do not create a separate review log.

## Code Documentation and Commenting Standards

Compiler passes and FX Graph transformations need an example before and after snippet to illustrate the transformation.

### Target Audience

Write code comments and documentation for a competent software engineer who is unfamiliar with AI inference internals.

Assume the reader understands programming, algorithms, data structures, and computer architecture, but may not understand:
- Transformer architecture and inference
- Attention mechanisms and KV caches
- Quantization and low-precision arithmetic
- GPU kernel execution and tensor layouts
- Mixture-of-experts architectures
- Speculative decoding
- Inference-specific performance optimizations

Do not assume familiarity with these concepts simply because they are common in AI inference engineering.

### Explain the Why, Not Just the What

Comments should explain:
1. What problem this code solves.
2. Why this particular approach is necessary.
3. What important assumptions or constraints influence the implementation.
4. What would go wrong if the implementation were changed incorrectly.

Avoid comments that simply translate code into English.

### Explain Specialized Terminology

When introducing an AI inference concept:
- Explain it in ordinary programming and computer architecture terminology.
- Define specialized terms before relying on them.
- Explain how the concept relates to the surrounding code.
- Use concrete examples when they make an explanation easier.

For example, don't just say "updates the KV cache." Explain that the KV cache stores previously computed attention information so that the model does not have to recompute it for every new generated token.

### Make Comments Understandable Independently

A reader should be able to understand an important function without having to research several other files or already know the underlying inference architecture.

Explain non-obvious inputs, outputs, tensor dimensions, memory layouts, and execution constraints.

When tensor dimensions are important, explain what each dimension represents rather than just giving its numerical shape.

### Prefer More Explanation Over Excessive Brevity

When deciding whether an important piece of implementation deserves an explanation, favor including one.

Use complete sentences and paragraphs when appropriate. Do not artificially constrain comments to one-line descriptions.

However, avoid repeating information that is already obvious from the code.

### Documentation Review

Before considering a change complete, review its comments from the perspective of a competent software engineer with no AI inference background.

Identify specialized terminology, unstated assumptions, unexplained optimizations, and implementation decisions that would be difficult for that reader to understand.

Rewrite or supplement the comments to address those problems.

## Transformation Example

This example documents removing a partition boundary, not removing the view:

```cpp
// Before (driver; types and scalar/list definitions abbreviated):
//   %x = func.call @segment_0(%input) // shape [rows,8]
//   %v = torch.aten.view %x, %shape   // %shape = [-1,2,4]
//   %out = func.call @segment_1(%v)
// After (driver):
//   %out = func.call @segment_0(%input)
// Body of the combined segment_0 called by that driver:
//   %x = torch.aten.neg %input
//   %v = torch.aten.view %x, %shape
//   %out = torch.aten.relu %v
//   return %out
//
// rows is the input's runtime row count. The program supplies the example view
// arguments 2 and 4; the pass does not choose them. Their product equals the
// original row width, 8, so -1 infers rows without changing the element count.
// Require contiguous input/result layouts and every view reader to stay in
// this segment. Return only the fresh relu result: returning the view itself
// could expose shared-storage behavior that the compiled boundary cannot keep.
```

## Quick Reference: Common Mistakes and Red Flags

| Incomplete pass | Required correction |
|---|---|
| Tests pass, so documentation is assumed complete | Review the changed code from the target reader's perspective. |
| Clear transformation prose but no IR example | Add labeled before/after IR at the implementation site. |
| Unexplained terms, dimensions, or numeric constants | Define them and distinguish program inputs/examples from pass prerequisites. |
| A final-answer explanation instead of source comments | Put the durable explanation beside the implementation; keep the handoff brief. |
| Copied policy scattered across files | Keep policy in its central specification and link it from a self-contained local explanation. |
| Broad comment churn or extra report files | Limit edits to this change and its directly affected documentation. |
