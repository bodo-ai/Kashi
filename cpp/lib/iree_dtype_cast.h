#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

#include "mlir/IR/Matchers.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/Support/MathExtras.h"

namespace kashi {

/// Test the literal dtype and layout operands against the cast's result type.
static inline bool
isLayoutPreservingDtypeCast(mlir::torch::Torch::AtenToDtypeOp cast,
                            mlir::Type elementType) {
  namespace Torch = mlir::torch::Torch;
  using mlir::torch::torch_upstream::MemoryFormat;
  using mlir::torch::torch_upstream::ScalarType;
  constexpr auto scalarTypeBits =
      std::numeric_limits<std::underlying_type_t<ScalarType>>::digits;
  // ScalarType is narrower than a Torch integer literal. Reject anything that
  // could wrap onto a valid dtype before the switch checks the supported IDs.
  std::int64_t dtype;
  if (!mlir::matchPattern(cast.getDtype(), Torch::m_TorchConstantInt(&dtype)) ||
      !llvm::isUInt<scalarTypeBits>(static_cast<std::uint64_t>(dtype))) {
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
  case ScalarType::Float4_e2m1fn_x2: {
    const std::optional<mlir::Type> converted =
        Torch::getTypeForScalarType(elementType.getContext(), scalarType);
    return converted && *converted == elementType;
  }
  default:
    return false;
  }
}

} // namespace kashi
