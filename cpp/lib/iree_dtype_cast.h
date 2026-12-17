// Utility functions relating to IREE dtype casting.

#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

#include "mlir/IR/Matchers.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/Support/MathExtras.h"

// See [partitioning](../../specs/partitioning.md) and 
// [dtype conversions](../../specs/partitioning.md#dtype-conversions)
// for the context in which dtype-related optimizations are performed.

namespace kashi {

/// Returns whether a cast is to the given `elementType` is without an explicit
/// layout change. 
///
/// `cast` comes from a Torch to.dtype operation;
/// `elementType` is the required destination MLIR element type. Its dtype
///   operand must be a supported constant ID, and its memory format must be
///   None or Preserve (`torch.preserve_format`).
///   A memory format is a PyTorch storage-order option,
///   such as Contiguous (last index varies fastest) or ChannelsLast (the index
///   representing per-item features varies fastest).
///
/// For example, Float with `elementType` f32 is accepted with either format;
/// Long with f32 is rejected because it requests 64-bit integers instead.
/// Explicit Contiguous or ChannelsLast formats, runtime dtype/format operands,
/// and unknown IDs are rejected rather than guessed from the result type.
static inline bool
isLayoutPreservingDtypeCast(mlir::torch::Torch::AtenToDtypeOp cast,
                            mlir::Type elementType) {
  namespace Torch = mlir::torch::Torch;
  using mlir::torch::torch_upstream::MemoryFormat;
  using mlir::torch::torch_upstream::ScalarType;
  constexpr auto scalarTypeBits =
      std::numeric_limits<std::underlying_type_t<ScalarType>>::digits;
  // Validate the literal before converting it to ScalarType: narrowing an
  // integer can discard high bits and turn an invalid ID into a supported one.
  // For example, if only eight bits were retained, 259 and -253 would both
  // become 3. Use the actual underlying type's value bits above, not an assumed
  // enum width, to reject out-of-range IDs before the supported-ID switch.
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
  // Torch-MLIR's mapping aborts for unrecognized scalar IDs. Only call it for
  // IDs it understands; return false for all others so the caller can leave
  // the operation unchanged rather than abort compilation.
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
