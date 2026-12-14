#pragma once

#include <cstdint>
#include <optional>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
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

/// Return the body only when the pass can reason in a single SSA block.
inline mlir::Block *getStraightLineBody(mlir::func::FuncOp function) {
  if (!function.getBody().hasOneBlock()) {
    return nullptr;
  }
  auto &body = function.front();
  if (llvm::any_of(body.without_terminator(), [](mlir::Operation &op) {
        return op.getNumRegions() != 0;
      })) {
    return nullptr;
  }
  return &body;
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

/// Find values whose aliases can reach a mutation or identity observer.
inline llvm::DenseSet<mlir::Value> findObservedAliases(mlir::Block &body) {
  using namespace mlir;
  using namespace mlir::torch::Torch;
  namespace TorchTraits = mlir::torch::Torch::OpTrait;
  llvm::DenseSet<Value> observed;
  llvm::DenseSet<Operation *> visited;
  llvm::SmallVector<Value> pending;
  auto mark = [&](Value value) {
    if (mayCarryAlias(value.getType()) && observed.insert(value).second) {
      pending.push_back(value);
    }
  };

  auto visit = [&](Operation *op) {
    if (!op || op->hasTrait<TorchTraits::HasValueSemantics>() ||
        isa<func::ReturnOp>(op) || !visited.insert(op).second) {
      return;
    }
    // Read-only views may share storage, while shape lists are not aliases
    // of the tensors they describe. For other ops without value semantics,
    // conservatively connect all alias-capable operands and results.
    if (isResize(op) || isa<AtenSliceTensorOp>(op)) {
      mark(op->getOperand(0));
    } else {
      llvm::for_each(op->getOperands(), mark);
    }
    llvm::for_each(op->getResults(), mark);
  };

  for (Operation &op : body.without_terminator()) {
    // The FX importer can use vtensor types at mutating driver boundaries.
    if (isa<Aten__Is__Op, Aten__Isnot__Op>(op) ||
        (!op.hasTrait<TorchTraits::ReadOnly>() && !isMemoryEffectFree(&op))) {
      llvm::for_each(op.getOperands(), mark);
      llvm::for_each(op.getResults(), mark);
    }
  }

  bool markedArguments = false;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (isa<BlockArgument>(value) && !markedArguments) {
      // Different Python arguments can refer to the same tensor or storage.
      markedArguments = true;
      llvm::for_each(body.getArguments(), mark);
    }
    visit(value.getDefiningOp());
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (use.getOperandNumber() == 0 ||
          !(isResize(user) || isa<AtenSliceTensorOp>(user))) {
        visit(user);
      }
    }
  }
  return observed;
}

/// Find aliases of returned values whose metadata callers can observe.
inline llvm::DenseSet<mlir::Value> findEscapes(mlir::Block &body) {
  using namespace mlir;
  // A returned view can have separately observable metadata, even when its
  // strides match its input and it shares the same storage.
  llvm::DenseSet<Value> escaped;
  auto outputs = body.getTerminator()->getOperands();
  escaped.insert(outputs.begin(), outputs.end());
  for (Operation &op : llvm::reverse(body.without_terminator())) {
    if (!op.hasTrait<torch::Torch::OpTrait::HasValueSemantics>() &&
        llvm::any_of(op.getResults(),
                     [&](Value v) { return escaped.contains(v); })) {
      auto operands = op.getOperands();
      escaped.insert(operands.begin(), operands.end());
    }
  }
  return escaped;
}

} // namespace kashi::torch_ir
