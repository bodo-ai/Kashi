#pragma once

#include <cstdint>

#include "mlir/IR/Matchers.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"

namespace kashi {

/// Test the literal dtype and layout operands against the cast's result type.
inline bool isLayoutPreservingDtypeCast(mlir::torch::Torch::AtenToDtypeOp cast,
                                        mlir::Type elementType) {
  namespace Torch = mlir::torch::Torch;
  using mlir::torch::torch_upstream::MemoryFormat;
  using mlir::torch::torch_upstream::ScalarType;
  std::int64_t dtype;
  if (!mlir::matchPattern(cast.getDtype(), Torch::m_TorchConstantInt(&dtype)) ||
      dtype < 0 || dtype >= static_cast<std::int64_t>(ScalarType::NumOptions)) {
    return false;
  }
  auto format = cast.getMemoryFormat();
  std::int64_t memoryFormat;
  if (!mlir::isa<Torch::NoneType>(format.getType()) &&
      (!mlir::matchPattern(format, Torch::m_TorchConstantInt(&memoryFormat)) ||
       memoryFormat != MemoryFormat::Preserve)) {
    return false;
  }

  const auto scalarType = static_cast<ScalarType>(dtype);
  // Torch-MLIR's mapping aborts for unsupported scalar IDs. Only call it for
  // supported PyTorch dtypes; keep all other cases in the driver.
  switch (scalarType) {
  case ScalarType::Bool:
  case ScalarType::Byte:
  case ScalarType::Char:
  case ScalarType::Short:
  case ScalarType::Int:
  case ScalarType::Long:
  case ScalarType::UInt32:
  case ScalarType::Half:
  case ScalarType::BFloat16:
  case ScalarType::Float:
  case ScalarType::Double:
  case ScalarType::ComplexHalf:
  case ScalarType::ComplexFloat:
  case ScalarType::ComplexDouble:
  case ScalarType::QUInt8:
  case ScalarType::QInt8:
  case ScalarType::QInt32:
  case ScalarType::Float8_e5m2:
  case ScalarType::Float8_e4m3fn:
  case ScalarType::Float8_e5m2fnuz:
  case ScalarType::Float8_e4m3fnuz:
  case ScalarType::Float8_e8m0fnu:
  case ScalarType::Float4_e2m1fn_x2:
    return Torch::getTypeForScalarType(elementType.getContext(), scalarType)
               .value() == elementType;
  default:
    return false;
  }
}

} // namespace kashi
