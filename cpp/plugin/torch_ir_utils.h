#pragma once

#include <cstdint>
#include <optional>

#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/Support/MathExtras.h"

namespace kashi::torch_ir {

/// Read a constant Torch integer without evaluating arbitrary IR.
inline std::optional<int64_t> constantInt(mlir::Value value) {
  if (auto constant =
          value.getDefiningOp<mlir::torch::Torch::ConstantIntOp>()) {
    return constant.getValueAttr().getInt();
  }
  return std::nullopt;
}

/// Normalize a constant axis and reject indices outside the rank.
inline std::optional<int64_t> normalizeAxis(mlir::Value value, int64_t rank) {
  auto dim = constantInt(value);
  if (!dim || *dim < -rank || *dim >= rank) {
    return std::nullopt;
  }
  return *dim < 0 ? *dim + rank : *dim;
}

/// Check whether the size query names the same tensor and axis.
inline bool isSizeOf(mlir::torch::Torch::AtenSizeIntOp size, mlir::Value input,
                     int64_t dim, int64_t rank) {
  return size && size.getSelf() == input &&
         normalizeAxis(size.getDim(), rank) == dim;
}

/// Compute a static element count without overflowing.
inline std::optional<int64_t>
staticElementCount(llvm::ArrayRef<int64_t> sizes) {
  int64_t count = 1;
  for (int64_t size : sizes) {
    if (size == mlir::torch::Torch::kUnknownSize ||
        llvm::MulOverflow(count, size, count)) {
      return std::nullopt;
    }
  }
  return count;
}

/// Identify tensors and containers that can carry aliases.
inline bool mayCarryAlias(mlir::Type type) {
  using namespace mlir::torch::Torch;
  return llvm::isa<BaseTensorType, AnyType, DictType, ListType, OptionalType,
                   TupleType, UnionType>(type);
}

/// Recognize Torch reshape and view operations.
inline bool isResize(mlir::Operation *op) {
  using namespace mlir::torch::Torch;
  return op && llvm::isa<AtenReshapeOp, AtenViewOp>(op);
}

/// Recognize producers of standard row-major strides.
inline bool hasCanonicalLayout(mlir::Value input) {
  using namespace mlir::torch::Torch;
  if (input.getDefiningOp<ValueTensorLiteralOp>()) {
    return true;
  }
  // clone(contiguous_format) allocates canonical strides. In contrast,
  // contiguous() may return its input with arbitrary singleton strides.
  constexpr int64_t contiguousFormat = 0;
  auto clone = input.getDefiningOp<AtenCloneOp>();
  return clone && llvm::isa<ValueTensorType>(clone.getSelf().getType()) &&
         constantInt(clone.getMemoryFormat()) == contiguousFormat;
}

} // namespace kashi::torch_ir
