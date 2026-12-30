#pragma once

#include <cstdint>
#include <memory>

namespace mlir {
class Operation;
class Pass;
} // namespace mlir

namespace kashi {
bool isFusedResidualFp8Quant(mlir::Operation &op);
void registerResidualFp8QuantLoweringPasses();
/// Fuse an eligible ROCm residual RMSNorm and row-major group quantizer.
/// If provided, applications counts replaced quantizers and must outlive the
/// pass.
std::unique_ptr<mlir::Pass>
createFuseResidualFp8QuantPass(std::uint64_t *applications = nullptr);
} // namespace kashi
