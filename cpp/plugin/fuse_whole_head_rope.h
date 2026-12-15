#ifndef KASHI_FUSE_WHOLE_HEAD_ROPE_H
#define KASHI_FUSE_WHOLE_HEAD_ROPE_H

#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Delay pure Torch normalization to its rotary consumer before outlining.
std::unique_ptr<mlir::Pass> createSinkRotaryNormalizationPass();
/// Inline whole-head rotary arithmetic into the RMSNorm reduction epilogue.
std::unique_ptr<mlir::Pass> createFuseWholeHeadRopePass();
} // namespace kashi

#endif // KASHI_FUSE_WHOLE_HEAD_ROPE_H
