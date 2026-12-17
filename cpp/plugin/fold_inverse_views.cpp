// Remove flatten/unflatten pairs before graph partitioning separates tensor
// arithmetic into compiled functions. A view changes a tensor's shape and index
// mapping while sharing its element storage; equal element values alone are not
// enough to remove one. The proofs below also protect runtime dimensions,
// element order, and any observable tensor identity or metadata.
// Shared layout and partition-boundary policy is documented in
// [partitioning](../../specs/partitioning.md#flattenunflatten-round-trip-removal).

#include "fold_inverse_views.h"
#include "torch_ir_utils.h"

#include <cstdint>
#include <optional>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

namespace {
using namespace mlir;
using namespace mlir::torch::Torch;
using kashi::torch_ir::constantInt;
using kashi::torch_ir::findEscapes;
using kashi::torch_ir::findObservedAliases;
using kashi::torch_ir::getStraightLineBody;

/// Return the product of the explicitly specified dimensions, or no proof if
/// the shape is outside the supported pattern. Read the actual shape list, not
/// just the result type: lists are mutable, so their construction operands are
/// not reliable if another operation can change the list before the view uses
/// it.
/// `sizes` is this view result's declared shape. `hasDynamicExtent` comes from
/// the original/restored tensor type: both view lists must infer one dimension
/// if that type contains '?', or neither may infer a dimension otherwise.
///
/// Every explicit dimension must be a positive integer literal matching the
/// type. At most one dimension may be unknown in the type, and its list entry
/// must be -1: Torch infers that dimension by dividing the tensor's element
/// count by the product returned here. A positive divisor makes zero elements
/// infer a unique extent of zero. Allowing an explicit zero alongside -1 would
/// instead require ambiguous division by zero. Reject multiple inferred
/// dimensions, unsupported dimension expressions, and products that overflow
/// int64_t rather than using a wrapped product as evidence that two shapes
/// agree.
std::optional<int64_t> getViewShapeFactor(Value shape, ArrayRef<int64_t> sizes,
                                          bool hasDynamicExtent) {
  auto list = shape.getDefiningOp<PrimListConstructOp>();
  if (!list || list->getNumOperands() != sizes.size() ||
      isListPotentiallyMutated(shape)) {
    return std::nullopt;
  }
  int64_t factor = 1;
  bool inferred = false;
  for (auto [dim, size] : llvm::zip_equal(list->getOperands(), sizes)) {
    if (size == kUnknownSize) {
      if (inferred || constantInt(dim) != -1) {
        return std::nullopt;
      }
      inferred = true;
    } else if (size <= 0 || constantInt(dim) != size ||
               llvm::MulOverflow(factor, size, factor)) {
      return std::nullopt;
    }
  }
  return inferred == hasDynamicExtent ? std::optional<int64_t>(factor)
                                      : std::nullopt;
}

/// Match two views that restore the original shape and linear element order.
/// For example, [rows,groups,elements] -> [rows,groups*elements] ->
/// [rows,groups,elements] merges and then splits adjacent dimensions without
/// permuting elements. Equal positive products of the explicit dimensions prove
/// that any -1 in each shape list infers the same runtime extent. Two identical
/// types containing '?' only say the extents are unknown, not that they are
/// equal.
///
/// The importer attaches kashi.dense_view only when both the input and result
/// are contiguous: the last index varies fastest through storage, followed by
/// the preceding indices (row-major order). Requiring this proof on both views
/// rules out a different storage traversal, but does not by itself prove shape
/// equality or make aliases safe to remove. The caller and observed-value
/// checks separately protect tensor identity, mutations, and escaping result
/// metadata.
AtenViewOp findInverseView(AtenViewOp outer, ValueTensorType intermediate,
                           ValueTensorType result,
                           const llvm::DenseSet<Value> &observed) {
  auto inner = outer->getOperand(0).getDefiningOp<AtenViewOp>();
  if (!inner || inner->getOperand(0).getType() != result ||
      intermediate.getOptionalDtype() != result.getOptionalDtype() ||
      !inner->hasAttrOfType<UnitAttr>("kashi.dense_view") ||
      !outer->hasAttrOfType<UnitAttr>("kashi.dense_view") ||
      observed.contains(inner->getOperand(0)) ||
      observed.contains(inner->getOperand(1)) ||
      observed.contains(outer->getOperand(1))) {
    return {};
  }
  const bool dynamic = llvm::is_contained(result.getSizes(), kUnknownSize);
  auto original =
      getViewShapeFactor(outer->getOperand(1), result.getSizes(), dynamic);
  auto flattened = getViewShapeFactor(inner->getOperand(1),
                                      intermediate.getSizes(), dynamic);
  if (!original || flattened != original) {
    return {};
  }
  return inner;
}

struct FoldInverseViews final
    : PassWrapper<FoldInverseViews, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FoldInverseViews)

  /// Return the registered name for the pre-partition pipeline.
  StringRef getArgument() const override { return "kashi-fold-inverse-views"; }

  /// Describe which view pairs can fold away.
  StringRef getDescription() const override {
    return "Fold proven nonescaping dense Torch view round trips";
  }

  /// Remove proven round trips before partitioning can leave the views between
  /// otherwise compilable runs of arithmetic. Analyze only straight-line
  /// bodies; the shared alias and escape proofs do not follow branches or
  /// nested regions.
  void runOnOperation() override {
    for (auto function : getOperation().getOps<func::FuncOp>()) {
      if (auto *body = getStraightLineBody(function)) {
        rewriteViews(*body);
      }
    }
  }

  /// Replace an unobservable view round trip with its original tensor,
  /// preserving an intermediate view if other operations still use it.
  ///
  /// Before (Torch IR; constant lists and tensor types abbreviated):
  /// \code
  ///   %flat = torch.aten.view %heads, %flat_shape {kashi.dense_view}
  ///       // shape [-1,1024]; [T,4,256] -> [T,1024]
  ///   %round_trip = torch.aten.view %flat, %head_shape {kashi.dense_view}
  ///       // shape [-1,4,256]; [T,1024] -> [T,4,256]
  ///   %out = torch.aten.relu %round_trip
  ///
  /// After (if %flat has no other users):
  ///   %out = torch.aten.relu %heads
  /// \endcode
  ///
  /// T is the number of tokens (input sequence items) processed, H the number
  /// of independent attention groups ("heads"), and D the number of features in
  /// each head; here the program supplies H=4 and D=256, not pass-specific
  /// constants. Each token has 4 consecutive groups of 256 elements. The shape
  /// operands %flat_shape = [-1,1024] and %head_shape = [-1,4,256] join those
  /// groups into a row and split the same row back without reordering elements.
  /// Both -1 entries infer T as the element count divided by 1024, even when T
  /// is zero. Matching '?' type dimensions without this arithmetic would not
  /// establish a round trip.
  ///
  /// Aliases are handles that may refer to the same tensor object or share its
  /// element storage. Keep the final view if its identity or a mutation through
  /// an alias is observable, or if it can reach a return: a returned view can
  /// have independent shape and strides (storage steps per index) even when
  /// their elements are shared.
  /// Mutable or observed shape lists also prevent the proof. If %flat has other
  /// users, redirect only %round_trip's users and leave %flat in place.
  static void rewriteViews(Block &body) {
    const auto observed = findObservedAliases(body);
    const auto escaped = findEscapes(body);
    for (Operation &op :
         llvm::make_early_inc_range(body.without_terminator())) {
      auto outer = dyn_cast<AtenViewOp>(op);
      if (!outer) {
        continue;
      }
      Value input = outer->getOperand(0);
      Value result = outer->getResult(0);
      if (escaped.contains(result) || observed.contains(input) ||
          observed.contains(result)) {
        continue;
      }
      auto intermediate = dyn_cast<ValueTensorType>(input.getType());
      auto target = dyn_cast<ValueTensorType>(result.getType());
      if (!intermediate || !target || !intermediate.hasSizes() ||
          !target.hasSizes() || intermediate.getOptionalSparsity() ||
          target.getOptionalSparsity()) {
        continue;
      }
      if (auto inner = findInverseView(outer, intermediate, target, observed)) {
        // The original tensor is defined before both views, so it is already
        // available at every replaced use. Rewiring does not move computations
        // across intervening runtime operations; the alias checks protect any
        // observable identity or mutation effects of those operations.
        result.replaceAllUsesWith(inner->getOperand(0));
        outer.erase();
        if (input.use_empty()) {
          inner.erase();
        }
      }
    }
  }
};
} // namespace

std::unique_ptr<mlir::Pass> kashi::createFoldInverseViewsPass() {
  return std::make_unique<FoldInverseViews>();
}
