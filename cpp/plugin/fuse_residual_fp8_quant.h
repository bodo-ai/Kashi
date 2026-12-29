#pragma once

#include <cstdint>
#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Fuse an eligible ROCm residual RMSNorm and row-major group quantizer.
/// If provided, applications counts replaced quantizers and must outlive the
/// pass.
std::unique_ptr<mlir::Pass>
createFuseResidualFp8QuantPass(std::uint64_t *applications = nullptr);
} // namespace kashi
