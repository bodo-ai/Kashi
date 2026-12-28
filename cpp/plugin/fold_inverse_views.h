#ifndef KASHI_FOLD_INVERSE_VIEWS_H
#define KASHI_FOLD_INVERSE_VIEWS_H

#include <cstdint>
#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Create a Kashi pass that uses an original tensor instead of inverse Torch
/// view pairs.  If nothing uses the intermediate view then the pair is
/// completely removed. Both views must have proven contiguous layouts and
/// immutable literal shape lists and at most one inferred dimension.
/// If nonnull, applications accumulates one per folded round trip and must
/// outlive the pass and any clones.
std::unique_ptr<mlir::Pass>
createFoldInverseViewsPass(std::uint64_t *applications = nullptr);
} // namespace kashi

#endif // KASHI_FOLD_INVERSE_VIEWS_H
