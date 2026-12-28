#ifndef KASHI_SINK_ROTARY_NORMALIZATION_H
#define KASHI_SINK_ROTARY_NORMALIZATION_H

#include <cstdint>
#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Construct a pass that delays normalization to rotary reads.
/// Move factors before norm and rope operations to make sure
/// the factors operation doesn't partition the graph making
/// whole head rope fusion pattern match split between partitions.
/// If nonnull, applications accumulates one per moved or metadata-retargeted
/// normalization chain and must outlive the pass and any clones.
std::unique_ptr<mlir::Pass>
createSinkRotaryNormalizationPass(std::uint64_t *applications = nullptr);
} // namespace kashi

#endif // KASHI_SINK_ROTARY_NORMALIZATION_H
