// Remove flatten/unflatten pairs before graph partitioning.
// A view changes a tensor's shape and index
// mapping while sharing its element storage; equal element values alone are not
// enough to remove one. The proofs below also protect runtime dimensions,
// element order, and any observable tensor identity or metadata.
// Shared layout and partition-boundary policy is documented in
// [partitioning](../../specs/partitioning.md#flattenunflatten-round-trip-removal).

#include "fold_inverse_views.h"
#include "optimization_pass.h"
#include "torch_ir_utils.h"

#include <cstdint>
#include <iterator>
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
using kashi::torch_ir::normalizeAxis;
using kashi::torch_ir::staticElementCount;

/// Return a shape-product proof, or no proof for unsupported view operands.
/// Dynamic shapes compare explicit products; fully static shapes compare total
/// element counts, including a -1 whose inferred extent has been specialized.
/// Read the shape list, not just the result type: a mutation can invalidate
/// its construction operands before the view uses them.
///
/// Every explicit dimension must be a positive integer literal matching the
/// type. At most one list entry may be -1, and an unknown type extent must use
/// it: Torch infers that dimension from the other dimensions and element count.
/// Reject multiple inferred dimensions, unsupported dimension expressions,
/// and products that overflow int64_t rather than using a wrapped product
/// as evidence that two shapes agree.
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
    auto specified = constantInt(dim);
    if (size == kUnknownSize || specified == -1) {
      if (inferred || specified != -1 ||
          (hasDynamicExtent && size != kUnknownSize)) {
        return std::nullopt;
      }
      inferred = true;
    } else if (size <= 0 || specified != size ||
               llvm::MulOverflow(factor, size, factor)) {
      return std::nullopt;
    }
  }
  if (!hasDynamicExtent) {
    return staticElementCount(sizes);
  }
  return inferred ? std::optional<int64_t>(factor) : std::nullopt;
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

/// Resolve metadata reads on the intermediate of a proven inverse view pair.
/// Equal explicit shape products prove the sole inferred extent comes from
/// the original tensor's unknown axis, even if the view moves that axis.
/// Size queries remain runtime reads; they no longer keep the flat view alive.
void foldIntermediateSizes(AtenViewOp view, Value source,
                           ValueTensorType intermediate,
                           ValueTensorType original) {
  auto sizes = intermediate.getSizes();
  auto sourceSizes = original.getSizes();
  auto unknown = llvm::find(sourceSizes, kUnknownSize);
  int64_t sourceAxis = std::distance(sourceSizes.begin(), unknown);
  for (Operation *user :
       llvm::make_early_inc_range(view.getResult().getUsers())) {
    auto allSizes = dyn_cast<AtenSizeOp>(user);
    auto oneSize = dyn_cast<AtenSizeIntOp>(user);
    if (!allSizes && !oneSize) {
      continue;
    }
    int64_t axis = 0;
    if (oneSize) {
      auto selected =
          normalizeAxis(oneSize.getDim(), static_cast<int64_t>(sizes.size()));
      if (!selected) {
        continue;
      }
      axis = *selected;
    }
    OpBuilder b(user);
    Location loc = user->getLoc();
    auto integer = IntType::get(b.getContext());
    auto constant = [&](int64_t value) -> Value {
      return ConstantIntOp::create(b, loc, integer, b.getI64IntegerAttr(value));
    };
    auto dimension = [&](int64_t index) -> Value {
      if (sizes[index] != kUnknownSize) {
        return constant(sizes[index]);
      }
      return AtenSizeIntOp::create(b, loc, integer, source,
                                   constant(sourceAxis));
    };
    Value replacement;
    if (oneSize) {
      replacement = dimension(axis);
    } else {
      SmallVector<Value> dimensions;
      for (int64_t index = 0; index < static_cast<int64_t>(sizes.size());
           ++index) {
        dimensions.push_back(dimension(index));
      }
      replacement =
          PrimListConstructOp::create(b, loc, allSizes.getType(), dimensions);
    }
    user->getResult(0).replaceAllUsesWith(replacement);
    user->erase();
  }
}

struct FoldInverseViews final : kashi::OptimizationPass<FoldInverseViews> {
  explicit FoldInverseViews(std::uint64_t *applications = nullptr)
      : OptimizationPass(applications) {}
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
  ///   %shape = torch.aten.size %flat
  ///   %round_trip = torch.aten.view %flat, %head_shape {kashi.dense_view}
  ///       // shape [-1,4,256]; [T,1024] -> [T,4,256]
  ///   %out = torch.aten.relu %round_trip
  ///
  /// After (if %flat has no other data users):
  ///   %tokens = torch.aten.size.int %heads, %zero
  ///   %shape = torch.prim.ListConstruct %tokens, %int1024
  ///   %out = torch.aten.relu %heads
  /// \endcode
  ///
  /// T is the number of tokens (input sequence items) processed, H the number
  /// of independent attention groups ("heads"), and D the number of features in
  /// each head; here H=4 and D=256. Each token has 4 consecutive groups of 256
  /// elements. Flattening joins those groups into a row of 1024 elements;
  /// unflattening splits the same row back into the same groups. Both -1
  /// entries infer T as the element count divided by 1024, even when T is zero.
  /// Matching '?' type dimensions without this arithmetic would not establish a
  /// round trip.
  ///
  /// Keep the final view if its identity or a mutation through
  /// an alias is observable, or if it can reach a return: a returned view can
  /// have independent shape and strides (storage steps per index) even when
  /// their elements are shared.
  /// Mutable or observed shape lists also prevent the proof. Resolve size reads
  /// using the proven shape relationship; retain %flat for other data users.
  void rewriteViews(Block &body) {
    const auto observed = findObservedAliases(body);
    const auto escaped = findEscapes(body);
    // Size folding can erase the next block operation, invalidating even an
    // early-increment iterator. Only current or earlier views can be erased.
    for (auto outer : llvm::to_vector(body.getOps<AtenViewOp>())) {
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
        Value source = inner->getOperand(0);
        result.replaceAllUsesWith(source);
        outer.erase();
        foldIntermediateSizes(inner, source, intermediate, target);
        if (input.use_empty()) {
          inner.erase();
        }
        recordApplication();
      }
    }
  }
};
} // namespace

std::unique_ptr<mlir::Pass>
kashi::createFoldInverseViewsPass(std::uint64_t *applications) {
  return std::make_unique<FoldInverseViews>(applications);
}
