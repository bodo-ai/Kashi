#ifndef KASHI_SINK_ROTARY_NORMALIZATION_H
#define KASHI_SINK_ROTARY_NORMALIZATION_H

#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Construct a pass that delays normalization to rotary reads.
/// Move only chains whose storage aliases and existing users permit delaying
/// execution.
std::unique_ptr<mlir::Pass> createSinkRotaryNormalizationPass();
} // namespace kashi

#endif // KASHI_SINK_ROTARY_NORMALIZATION_H
