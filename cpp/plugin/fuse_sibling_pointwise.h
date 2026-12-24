#ifndef KASHI_FUSE_SIBLING_POINTWISE_H
#define KASHI_FUSE_SIBLING_POINTWISE_H

#include <cstdint>
#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Return a module pass combining compatible read-only pointwise siblings.
/// It preserves each result and requires a proven common iteration domain.
/// If nonnull, applications counts merged pairs and must outlive pass clones.
std::unique_ptr<mlir::Pass>
createFuseSiblingPointwisePass(std::uint64_t *applications = nullptr);
} // namespace kashi

#endif // KASHI_FUSE_SIBLING_POINTWISE_H
