#ifndef KASHI_IREE_BOUNDARY_H
#define KASHI_IREE_BOUNDARY_H

#include <optional>

#include "../plugin/fuse_residual_fp8_quant.h"
#include "iree_dtype_cast.h"
#include "mlir/IR/Diagnostics.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"

namespace kashi {
/// Recognize ATen operations explicitly retained in the driver. Pre-partition
/// transformations must use the same cuts as outlining when localizing work.
inline bool isExplicitBoundary(llvm::StringRef name) {
  namespace Torch = mlir::torch::Torch;
  return name == "torch.aten.size" || name.starts_with("torch.aten.size.") ||
         name == "torch.aten.sym_size" ||
         name.starts_with("torch.aten.sym_size.") ||
         name == "torch.aten._unsafe_view" ||
         name.starts_with("torch.aten._unsafe_view.") ||
         name == "torch.aten.unsafe_split" ||
         name.starts_with("torch.aten.unsafe_split.") ||
         name == "torch.aten.unsafe_split_with_sizes" ||
         name.starts_with("torch.aten.unsafe_split_with_sizes.") ||
         name == "torch.aten.clone" || name.starts_with("torch.aten.clone.") ||
         // Tensor lists are assembled in the driver. Torch-MLIR's cat
         // lowering needs an in-segment ListConstruct, not a list argument.
         name == Torch::AtenCatOp::getOperationName() ||
         // Copies can change devices or consume strided inputs, neither of
         // which the compiled segment ABI can represent faithfully.
         name == "torch.aten._to_copy" ||
         name.starts_with("torch.aten._to_copy.") ||
         // Custom kernels may only partially write an output buffer. Keep
         // zero initialization and the subsequent mutation on the same storage.
         name == "torch.aten.zeros" || name.starts_with("torch.aten.zeros.") ||
         name == "torch.aten.empty" || name.starts_with("torch.aten.empty.") ||
         name.starts_with("torch.aten.empty_") ||
         name == "torch.aten.new_empty" ||
         name.starts_with("torch.aten.new_empty.") ||
         name.starts_with("torch.aten.new_empty_");
}

namespace detail {
/// Recognize opaque Torch operations assigned to the driver.
inline bool isCustomOp(mlir::Operation &op) {
  return op.getName().getStringRef() ==
         mlir::torch::Torch::OperatorOp::getOperationName();
}

/// Detect tensors nested inside Torch container types.
inline bool containsTensor(mlir::Type type) {
  namespace Torch = mlir::torch::Torch;
  if (mlir::isa<Torch::BaseTensorType>(type)) {
    return true;
  }
  if (auto list = mlir::dyn_cast<Torch::ListType>(type)) {
    return containsTensor(list.getContainedType());
  }
  return false;
}

/// Detect integers nested inside Torch container types.
inline bool containsInt(mlir::Type type) {
  namespace Torch = mlir::torch::Torch;
  if (mlir::isa<Torch::IntType>(type)) {
    return true;
  }
  if (auto list = mlir::dyn_cast<Torch::ListType>(type)) {
    return containsInt(list.getContainedType());
  }
  return false;
}

/// Identify list operations that must remain in the driver.
inline bool
isDriverList(mlir::Operation &op,
             llvm::function_ref<bool(mlir::Operation *)> isConstant) {
  using namespace mlir;
  namespace Torch = torch::Torch;
  StringRef name = op.getName().getStringRef();
  if (name == Torch::PrimListConstructOp::getOperationName()) {
    auto list = dyn_cast<Torch::ListType>(op.getResult(0).getType());
    if (!list) {
      return false;
    }
    Type element = list.getContainedType();
    return containsTensor(element) ||
           (containsInt(element) &&
            !llvm::all_of(op.getOperands(), [&](Value value) {
              return isConstant(value.getDefiningOp());
            }));
  }
  if (name == Torch::PrimListUnpackOp::getOperationName()) {
    auto list = dyn_cast<Torch::ListType>(op.getOperand(0).getType());
    return list && (containsTensor(list.getContainedType()) ||
                    !isConstant(op.getOperand(0).getDefiningOp()));
  }
  return false;
}

/// Recognize a dtype change that must produce storage separate from its input.
/// Generally, real dtype changes like float to int get new storage.
/// Casts to the same dtype with copy=false don't get new storage.
/// Layout changes also generate new storage.
inline bool isValueDtypeConversion(mlir::Operation &op) {
  using namespace mlir;
  namespace Torch = torch::Torch;
  auto cast = dyn_cast<Torch::AtenToDtypeOp>(&op);
  if (!cast) {
    return false;
  }
  auto input = dyn_cast<Torch::ValueTensorType>(cast.getSelf().getType());
  auto result = dyn_cast<Torch::ValueTensorType>(cast.getType());
  if (!input || !input.hasDtype() || !result || !result.hasDtype()) {
    return false;
  }
  Type from = input.getDtype();
  Type to = result.getDtype();
  return from != to && from.isIntOrFloat() && to.isIntOrFloat() &&
         isLayoutPreservingDtypeCast(cast, to);
}
} // namespace detail

/// Determine whether the PyTorch driver must retain this operation.
inline mlir::FailureOr<bool>
isTentativeBoundary(mlir::Operation &op,
                    llvm::function_ref<bool(mlir::Operation *)> isConstant,
                    std::optional<bool> schemaAliases = std::nullopt) {
  using namespace mlir;
  namespace Torch = torch::Torch;
  StringRef name = op.getName().getStringRef();
  if (isFusedResidualFp8Quant(op)) {
    return false;
  }
  bool boundary = detail::isCustomOp(op) || isExplicitBoundary(name) ||
                  detail::isDriverList(op, isConstant);
  if (name.starts_with("torch.aten.")) {
    if (!schemaAliases && !op.getName().isRegistered()) {
      return op.emitError("unknown ATen operation: ") << name;
    }
    bool aliases = schemaAliases
                       ? *schemaAliases
                       : !op.hasTrait<Torch::OpTrait::HasValueSemantics>();
    boundary = boundary || (aliases && !detail::isValueDtypeConversion(op));
  }
  if (!boundary && !name.starts_with("torch.aten.") &&
      !name.starts_with("torch.constant.") &&
      name != Torch::ValueTensorLiteralOp::getOperationName() &&
      name != Torch::PrimListConstructOp::getOperationName() &&
      name != Torch::PrimListUnpackOp::getOperationName()) {
    if (!op.getName().isRegistered()) {
      return op.emitError("unknown Torch operation: ") << name;
    }
    boundary = !op.hasTrait<Torch::OpTrait::HasValueSemantics>();
  }
  return boundary;
}
} // namespace kashi

#endif // KASHI_IREE_BOUNDARY_H
