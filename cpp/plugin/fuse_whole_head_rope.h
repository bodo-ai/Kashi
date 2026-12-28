#ifndef KASHI_FUSE_WHOLE_HEAD_ROPE_H
#define KASHI_FUSE_WHOLE_HEAD_ROPE_H

#include <cstdint>
#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Construct a pass that exposes whole-head normalization/rotation.
/// The starting point is code with separate gathered tensors for partner
/// (from norm), cos, and sin followed by a linalg needing no tensor.extracts.
/// This pass replaces those gathers with “gather a raw value and normalize it.”
/// This means that all the gathered tensors can be eliminated and the
/// work to create them can then be fused into the subsequent operations.
/// If nonnull, applications accumulates one per fused root and must outlive
/// the pass and any clones.
std::unique_ptr<mlir::Pass>
createFuseWholeHeadRopePass(std::uint64_t *applications = nullptr);
} // namespace kashi

#endif // KASHI_FUSE_WHOLE_HEAD_ROPE_H
