#ifndef KASHI_FUSE_WHOLE_HEAD_ROPE_H
#define KASHI_FUSE_WHOLE_HEAD_ROPE_H

#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Construct an owning module pass that delays normalization to rotary reads.
/// Run on imported Torch IR before Kashi partitions it into compiled functions.
/// Move only chains whose storage aliases and existing users permit delaying
/// execution; preserve all arithmetic and rounding. This pass is independent
/// of the target device and leaves unmatched chains unchanged.
std::unique_ptr<mlir::Pass> createSinkRotaryNormalizationPass();
/// Construct an owning module pass exposing whole-head normalization/rotation.
/// Run after IREE GlobalOptimization, before it creates kernel dispatches.
/// Match [tokens, heads, channels] bfloat16 results: tokens are input items,
/// heads are independent vectors, and channels their numeric components.
/// Recompute normalized rotary partners from raw values and shared row sums,
/// preserving intermediate rounding. This portable rewrite enables, but does
/// not guarantee, dispatch fusion and leaves unmatched dataflow unchanged.
std::unique_ptr<mlir::Pass> createFuseWholeHeadRopePass();
} // namespace kashi

#endif // KASHI_FUSE_WHOLE_HEAD_ROPE_H
