#ifndef KASHI_REDUNDANT_RESIZE_H
#define KASHI_REDUNDANT_RESIZE_H

#include <cstdint>
#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Create the native pass that eliminates redundant Torch resizes.
/// If nonnull, applications accumulates one per identity removal or chain
/// bypass and must outlive the pass and any clones.
std::unique_ptr<mlir::Pass>
createRedundantResizePass(std::uint64_t *applications = nullptr);
} // namespace kashi

#endif // KASHI_REDUNDANT_RESIZE_H
