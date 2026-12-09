#ifndef KASHI_REDUNDANT_RESIZE_H
#define KASHI_REDUNDANT_RESIZE_H

#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
std::unique_ptr<mlir::Pass> createRedundantResizePass();
}

#endif // KASHI_REDUNDANT_RESIZE_H
