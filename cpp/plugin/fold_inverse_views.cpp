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

/// Prove each explicit extent and count the static factors. If a dimension
/// is inferred, require it to be the only dynamic axis and every other
/// extent to be positive, so inference is unambiguous even for zero elements.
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

/// Match a dense view round trip (for example [T,H,D] -> [T,H*D] -> [T,H,D]).
/// Equal positive static factors prove that both -1s infer the same extent;
/// matching dynamic tensor types alone would not prove this.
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

  /// Fold inverse views before they can split otherwise compilable runs.
  void runOnOperation() override {
    for (auto function : getOperation().getOps<func::FuncOp>()) {
      if (auto *body = getStraightLineBody(function)) {
        rewriteViews(*body);
      }
    }
  }

  // Before (Torch MLIR, with constant lists and types abbreviated):
  //   %flat = torch.aten.view %heads, %flat_shape {kashi.dense_view}
  //       // [-1,1024], [T,4,256] -> [T,1024]
  //   %round_trip = torch.aten.view %flat, %head_shape {kashi.dense_view}
  //       // [-1,4,256], [T,1024] -> [T,4,256]
  //   %out = torch.aten.relu %round_trip
  //
  // After:
  //   %out = torch.aten.relu %heads
  //
  // Both views are dense and infer T from the same number of elements
  // divided by 1024 (= 4 * 256), so forwarding %heads preserves its shape
  // and element order. Two matching `?` dimensions would not be a proof.
  // Keep the round trip if its result escapes or an alias is observed. If
  // %flat has other users, only remove the second view and keep %flat.
  //
  /// Keep live intermediate views and any round trip with observable aliases.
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
        // The original value dominates the final view even if the pair spans
        // a driver boundary. The alias checks rule out observable changes.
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
