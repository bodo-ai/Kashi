#ifndef KASHI_LOCALIZE_INDEX_GENERATORS_H
#define KASHI_LOCALIZE_INDEX_GENERATORS_H

#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Create a pre-partition pass that localizes constant-only integer/bool
/// generators so their consumers can fuse without transporting index tensors.
std::unique_ptr<mlir::Pass> createLocalizeIndexGeneratorsPass();
} // namespace kashi

#endif // KASHI_LOCALIZE_INDEX_GENERATORS_H
