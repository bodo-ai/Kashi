#ifndef KASHI_LOCALIZE_INDEX_GENERATORS_H
#define KASHI_LOCALIZE_INDEX_GENERATORS_H

#include <cstdint>
#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Create a pre-partition pass that localizes constant-only integer/bool
/// generators so their consumers can fuse without transporting index tensors.
/// If nonnull, applications counts rewritten consumers and must outlive clones.
std::unique_ptr<mlir::Pass>
createLocalizeIndexGeneratorsPass(std::uint64_t *applications = nullptr);
} // namespace kashi

#endif // KASHI_LOCALIZE_INDEX_GENERATORS_H
