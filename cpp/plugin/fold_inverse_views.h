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
/// dimensions and at most one -1 inferred dimension. Equal explicit-dimension
/// products and the original/restored type match must prove the same runtime
/// shape. A pair is retained when tensor identity, alias mutations, or returned
/// tensor metadata could expose the difference between the final view and the
/// original tensor, or when any proof is unavailable. The intermediate view
/// remains if it has other users; otherwise both redundant views are erased.
std::unique_ptr<mlir::Pass> createFoldInverseViewsPass();
} // namespace kashi

#endif // KASHI_FOLD_INVERSE_VIEWS_H
