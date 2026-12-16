#ifndef KASHI_FOLD_INVERSE_VIEWS_H
#define KASHI_FOLD_INVERSE_VIEWS_H

#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Return an owning pass instance that removes inverse Torch view pairs before
/// partitioning the graph into compiled functions. Only straight-line functions
/// without nested regions are analyzed. Both views must have importer-proven
/// contiguous layouts and immutable literal shape lists with positive explicit
/// dimensions and at most one -1 inferred dimension. A pair is retained when
/// tensor identity, alias mutations, or returned tensor metadata could expose
/// the difference between the final view and the original tensor.
std::unique_ptr<mlir::Pass> createFoldInverseViewsPass();
} // namespace kashi

#endif // KASHI_FOLD_INVERSE_VIEWS_H
