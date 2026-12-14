#ifndef KASHI_FOLD_INVERSE_VIEWS_H
#define KASHI_FOLD_INVERSE_VIEWS_H

#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Create the pre-partition pass that removes proven dense view round trips.
std::unique_ptr<mlir::Pass> createFoldInverseViewsPass();
} // namespace kashi

#endif // KASHI_FOLD_INVERSE_VIEWS_H
