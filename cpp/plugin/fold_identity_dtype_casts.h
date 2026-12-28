#ifndef KASHI_FOLD_IDENTITY_DTYPE_CASTS_H
#define KASHI_FOLD_IDENTITY_DTYPE_CASTS_H

#include <cstdint>
#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Create a pass that removes Torch dtype casts proven to return their input.
/// If nonnull, applications accumulates one per removed identity cast and must
/// outlive the pass and any clones.
std::unique_ptr<mlir::Pass>
createFoldIdentityDtypeCastsPass(std::uint64_t *applications = nullptr);
} // namespace kashi

#endif // KASHI_FOLD_IDENTITY_DTYPE_CASTS_H
