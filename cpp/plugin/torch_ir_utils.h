// Common utility functions for torch IR.

#pragma once

#include <cstdint>
#include <iterator>
#include <optional>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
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

/// Return the sole function block if none of its operations has a nested body;
/// otherwise return nullptr. The shared alias and escape scans assume this
/// straight-line ordering. They do not merge information across branch joins,
/// inspect loop bodies, or analyze arbitrary control flow, so callers must skip
/// functions outside this supported structure rather than overlook hidden uses.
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

/// Return a conservative set of values whose aliases can reach a mutation or
/// an object-identity test.
///
/// Seed the search at possible observers, then follow operand/result
/// connections in both directions through operations without HasValueSemantics.
/// That trait permits reasoning from values rather than tensor identity or
/// shared storage; such operations stop this search. Other unfamiliar
/// operations conservatively connect all alias-capable inputs and outputs,
/// which can retain safe-to-remove views. This is not a precise storage-alias
/// analysis, and it only supports the single, unnested block accepted by
/// getStraightLineBody. Returns are handled separately by findEscapes because
/// callers can observe returned metadata.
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
    // A read-only view still connects its result to the source tensor's
    // storage. Its shape list contains integers describing dimensions, not
    // aliases of that storage; neither using a list for a view nor sharing the
    // list with another view connects their tensors. Callers separately reject
    // mutated shape lists. For other operations without value semantics,
    // connect all alias-capable operands and results rather than assume they
    // are independent.
    if (isResize(op) || isa<AtenSliceTensorOp>(op)) {
      mark(op->getOperand(0));
    } else {
      llvm::for_each(op->getOperands(), mark);
    }
    llvm::for_each(op->getResults(), mark);
  };

  for (Operation &op : body.without_terminator()) {
    // The Python-graph importer can use vtensor (value-tensor) types even at
    // runtime calls that mutate tensors. The type alone is therefore not a
    // no-mutation guarantee: use operation traits and memory effects, and also
    // include identity tests even though they do not write element storage.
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
      // Separate parameters need not have disjoint storage: a Python caller can
      // pass (x, x) or (x, x.view(...)). Once one argument reaches an observer,
      // include every alias-capable argument: storage independence is not
      // given.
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

/// Return values that may carry an alias or metadata dependency to a function
/// result. A returned view can share all elements with its input yet remain a
/// distinct tensor object with independent sizes, strides (storage steps per
/// index), and storage offset. Forwarding the input could change identity tests
/// or the effect of later metadata mutations performed by the Python caller.
///
/// Scan the accepted straight-line block backwards, following every operand of
/// an operation whose result escapes unless it has HasValueSemantics. This is
/// deliberately broader than exact storage aliasing: containers and shape-list
/// dependencies may be included too. It is not a control-flow or nested-region
/// analysis; callers must first use getStraightLineBody.
inline llvm::DenseSet<mlir::Value> findEscapes(mlir::Block &body) {
  using namespace mlir;
  // Start with every returned value, even if it has no in-function observers.
  // External callers are outside the mutation/identity scan above.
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

inline void eraseWithFxElision(mlir::Operation *op,
                               llvm::SmallVectorImpl<int64_t> &elided) {
  if (auto ids =
          op->getAttrOfType<mlir::DenseI64ArrayAttr>("kashi.fx_source")) {
    llvm::copy_if(ids.asArrayRef(), std::back_inserter(elided),
                  [](int64_t id) { return id >= 0; });
  }
  op->erase();
}

inline void recordFxElisions(mlir::Operation *function,
                             llvm::SmallVectorImpl<int64_t> &elided) {
  if (elided.empty()) {
    return;
  }
  if (auto prior =
          function->getAttrOfType<mlir::DenseI64ArrayAttr>("kashi.fx_elided")) {
    llvm::append_range(elided, prior.asArrayRef());
  }
  function->setAttr("kashi.fx_elided", mlir::DenseI64ArrayAttr::get(
                                           function->getContext(), elided));
}

} // namespace kashi::torch_ir
