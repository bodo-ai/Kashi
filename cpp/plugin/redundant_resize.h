#ifndef KASHI_REDUNDANT_RESIZE_H
#define KASHI_REDUNDANT_RESIZE_H

#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Create the native pass that eliminates proven redundant Torch resizes.
std::unique_ptr<mlir::Pass> createRedundantResizePass();
} // namespace kashi

#endif // KASHI_REDUNDANT_RESIZE_H
