#ifndef KASHI_SINK_ROTARY_NORMALIZATION_H
#define KASHI_SINK_ROTARY_NORMALIZATION_H

#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Construct a pass that delays normalization to rotary reads.
/// Move factors before norm and rope operations to make sure
/// the factors operation doesn't partition the graph making
/// whole head rope fusion pattern match split between partitions.
std::unique_ptr<mlir::Pass> createSinkRotaryNormalizationPass();
} // namespace kashi

#endif // KASHI_SINK_ROTARY_NORMALIZATION_H
