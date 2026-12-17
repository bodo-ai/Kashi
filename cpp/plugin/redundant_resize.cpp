// Removes proven redundant Torch reshape, view and slice ops.

#include "redundant_resize.h"
#include "torch_ir_utils.h"

#include <cassert>
#include <cstdint>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace {
using namespace mlir;
using namespace mlir::torch::Torch;
using kashi::torch_ir::constantInt;
using kashi::torch_ir::findEscapes;
using kashi::torch_ir::findObservedAliases;
using kashi::torch_ir::getStraightLineBody;
using kashi::torch_ir::hasCanonicalLayout;
using kashi::torch_ir::isResize;
using kashi::torch_ir::isSizeOf;
using kashi::torch_ir::normalizeAxis;
using kashi::torch_ir::staticElementCount;

/// Require one shape operand per input axis. Each must be a constant equal
/// to the input type's known size or an aten.size.int query of that same
/// input and axis (including its equivalent negative axis). An unknown
/// size in the type alone is not evidence of equality.
bool matchesInputShape(ValueRange dims, Value input, ArrayRef<int64_t> sizes) {
  return dims.size() == sizes.size() &&
         llvm::all_of(llvm::enumerate(dims), [&](auto indexed) {
           auto [dim, extent] = indexed;
           return (sizes[dim] >= 0 && constantInt(extent) == sizes[dim]) ||
                  isSizeOf(extent.template getDefiningOp<AtenSizeIntOp>(),
                           input, static_cast<int64_t>(dim),
                           static_cast<int64_t>(sizes.size()));
         });
}

struct ShapePattern {
  std::optional<int64_t> dynamicAxis;
  int64_t staticProduct;
};

/// All but one extent must be positive literals matching the declared shape.
std::optional<ShapePattern> matchShape(ValueRange dims,
                                       ArrayRef<int64_t> sizes) {
  if (dims.size() != sizes.size()) {
    return std::nullopt;
  }
  std::optional<int64_t> axis;
  llvm::SmallVector<int64_t> factors;
  for (auto [i, size] : llvm::enumerate(sizes)) {
    if (size == kUnknownSize && !axis) {
      axis = static_cast<int64_t>(i);
    } else if (size > 0 && constantInt(dims[i]) == size) {
      factors.push_back(size);
    } else {
      return std::nullopt;
    }
  }
  auto product = staticElementCount(factors);
  if (!product) {
    return std::nullopt;
  }
  return ShapePattern{axis, *product};
}

struct SymbolicShape {
  Value origin;
  int64_t dynamicAxis;
  // For [2*N, 64], extentScale is 2 and elementScale is 128 (128*N elements).
  int64_t extentScale;
  int64_t elementScale;
};
using SymbolicShapes = llvm::DenseMap<Value, SymbolicShape>;

/// Only executable shape lists establish static extents at the FX boundary.
PrimListConstructOp shapeList(Operation *op) {
  Value list;
  if (isResize(op) || isa<AtenNewEmptyOp, AtenNewZerosOp>(op)) {
    list = op->getOperand(1);
  } else if (isa<AtenEmptyMemoryFormatOp, AtenZerosOp>(op)) {
    list = op->getOperand(0);
  } else {
    return {};
  }
  return list.getDefiningOp<PrimListConstructOp>();
}

/// A clone preserves extents, but does not validate a caller's tensor type.
void propagateClone(AtenCloneOp clone, SymbolicShapes &shapes,
                    const llvm::DenseSet<Value> &observed) {
  Value source = clone.getSelf();
  Value result = clone.getResult();
  if (observed.contains(source) || observed.contains(result) ||
      !hasCanonicalLayout(result) || source.getType() != result.getType()) {
    return;
  }
  if (auto known = shapes.find(source); known != shapes.end()) {
    auto fact = known->second;
    shapes.try_emplace(result, fact);
    return;
  }
  auto *producer = source.getDefiningOp();
  if (!producer) {
    return;
  }
  auto list = shapeList(producer);
  auto type = cast<ValueTensorType>(source.getType());
  if (!list || observed.contains(list.getResult()) ||
      isListPotentiallyMutated(list.getResult()) || !type.hasSizes()) {
    return;
  }
  auto pattern = matchShape(list->getOperands(), type.getSizes());
  if (pattern && pattern->dynamicAxis) {
    SymbolicShape fact{source, *pattern->dynamicAxis, 1,
                       pattern->staticProduct};
    shapes.try_emplace(source, fact);
    shapes.try_emplace(result, fact);
  }
}

/// The inferred coefficient must be exact even when the symbolic extent is
/// zero.
std::optional<SymbolicShape>
symbolicResize(ValueRange dims, int64_t axis, Value input,
               int64_t staticProduct, const SymbolicShapes &shapes,
               const llvm::DenseSet<Value> &observed) {
  auto fact = shapes.find(input);
  if (fact == shapes.end() || fact->second.elementScale % staticProduct != 0) {
    return std::nullopt;
  }
  const int64_t scale = fact->second.elementScale / staticProduct;
  Value extent = dims[axis];
  if (constantInt(extent) != -1) {
    auto query = extent.getDefiningOp<AtenSizeIntOp>();
    if (!query || observed.contains(query.getSelf())) {
      return std::nullopt;
    }
    auto queried = shapes.find(query.getSelf());
    if (queried == shapes.end()) {
      return std::nullopt;
    }
    auto queriedType = cast<ValueTensorType>(query.getSelf().getType());
    const auto rank = static_cast<int64_t>(queriedType.getSizes().size());
    if (normalizeAxis(query.getDim(), rank) != queried->second.dynamicAxis ||
        queried->second.origin != fact->second.origin ||
        queried->second.extentScale != scale) {
      return std::nullopt;
    }
  }
  return SymbolicShape{fact->second.origin, axis, scale,
                       fact->second.elementScale};
}

/// Record a derived extent only after proving the reshape cannot fail.
bool proveResize(ValueRange dims, Value input, Value result,
                 SymbolicShapes &shapes,
                 const llvm::DenseSet<Value> &observed) {
  auto source = cast<ValueTensorType>(input.getType());
  auto target = cast<ValueTensorType>(result.getType());
  auto pattern = matchShape(dims, target.getSizes());
  if (!pattern || source.getOptionalDtype() != target.getOptionalDtype()) {
    return false;
  }
  if (!pattern->dynamicAxis) {
    return pattern->staticProduct == staticElementCount(source.getSizes());
  }
  auto fact = symbolicResize(dims, *pattern->dynamicAxis, input,
                             pattern->staticProduct, shapes, observed);
  if (!fact) {
    return false;
  }
  shapes.insert_or_assign(result, *fact);
  return true;
}

/// Rewire to the base while preserving the final op's shape operand.
void bypassResize(Operation *op, Value input,
                  llvm::SmallVectorImpl<Operation *> &dead) {
  Operation *previous = input.getDefiningOp();
  op->setOperand(0, previous->getOperand(0));
  if (input.use_empty()) {
    dead.push_back(previous);
  }
}

/// Prove that slicing neither offsets nor truncates the input.
bool isFullSlice(AtenSliceTensorOp slice, ValueTensorType type) {
  const auto sizes = type.getSizes();
  const auto rank = static_cast<int64_t>(sizes.size());
  auto dim = normalizeAxis(slice.getDim(), rank);
  if (!dim || constantInt(slice.getStep()) != 1 ||
      (!slice.getStart().getDefiningOp<ConstantNoneOp>() &&
       constantInt(slice.getStart()) != 0)) {
    return false;
  }
  Value end = slice.getEnd();
  auto bound = constantInt(end);
  const int64_t size = sizes[*dim];
  return end.getDefiningOp<ConstantNoneOp>() ||
         (size >= 0 && bound && *bound >= size) ||
         isSizeOf(end.getDefiningOp<AtenSizeIntOp>(), slice.getSelf(), *dim,
                  rank);
}

/// Replace an identity operation with its first operand.
void forwardInput(Operation *op) {
  op->getResult(0).replaceAllUsesWith(op->getOperand(0));
  op->erase();
}

// Support two cases: identity removal and chain collapse.
//
// IDENTITY REMOVAL
//
// Before: the reshape is consumed by neg and does not escape.
//   %x = torch.vtensor.literal(dense<1.0> : tensor<4xf32>)
//       : !torch.vtensor<[4],f32>
//   %four = torch.constant.int 4
//   %shape = torch.prim.ListConstruct %four
//       : (!torch.int) -> !torch.list<int>
//   %r = torch.aten.reshape %x, %shape
//       : !torch.vtensor<[4],f32>, !torch.list<int> -> !torch.vtensor<[4],f32>
//   %y = torch.aten.neg %r : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
//
// After: the literal proves layout and the shape operand proves equality.
// The definitions of %x, %four and %shape are unchanged.
//   %y = torch.aten.neg %x : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
//
// CHAIN COLLAPSE
// Before: both resizes preserve six elements on canonical
// layout. The intermediate has a side user. The omitted constant lists are
// %shape_2x3 = [2,3] and %shape_3x2 = [3,2]: program-supplied examples of
// grouping the same six consecutive elements; the pass does not choose them.
//   %x = torch.vtensor.literal(dense<1.0> : tensor<6xf32>)
//       : !torch.vtensor<[6],f32>
//   %r = torch.aten.reshape %x, %shape_2x3
//       : !torch.vtensor<[6],f32>, !torch.list<int> ->
//       !torch.vtensor<[2,3],f32>
//   %side = torch.aten.neg %r
//       : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
//   %v = torch.aten.view %r, %shape_3x2
//       : !torch.vtensor<[2,3],f32>, !torch.list<int> ->
//       !torch.vtensor<[3,2],f32>
//
// After: the final view uses %x and its original shape list. The reshape
// stays because %side still uses it. Only the final view changes:
//   %v = torch.aten.view %x, %shape_3x2
//       : !torch.vtensor<[6],f32>, !torch.list<int> ->
//       !torch.vtensor<[3,2],f32>

struct EliminateRedundantResize final
    : PassWrapper<EliminateRedundantResize, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EliminateRedundantResize)

  /// Return the registered pass pipeline name.
  StringRef getArgument() const override {
    return "kashi-eliminate-redundant-resize";
  }
  /// Describe the supported identity and chain rewrites.
  StringRef getDescription() const override {
    return "Eliminate proven redundant Torch reshape, view and slice ops";
  }

  /// Analyze only functions accepted by the shared straight-line-body check.
  /// The shared mutation/identity and returned-metadata scans do not follow
  /// branch joins or nested loop/conditional bodies. Skip such functions rather
  /// than remove a view whose aliases might be observed in an unexamined
  /// region.
  void runOnOperation() override {
    for (auto function : getOperation().getOps<func::FuncOp>()) {
      if (auto *body = getStraightLineBody(function)) {
        rewriteResizes(*body);
      }
    }
  }

  /// Fold identities and collapse chains while keeping live intermediates.
  /// The shared alias scans reject mutation and identity observers. Identity
  /// removal also excludes escaping results because callers can observe their
  /// separate tensor metadata. Chain collapse instead keeps the final view and
  /// its shape operand, so it need not exclude an escaping final result.
  /// See [partitioning](../../specs/partitioning.md#pipeline-order) for shared
  /// pre-partition policy and the complementary inverse-view pass.
  static void rewriteResizes(Block &body) {
    SymbolicShapes shapes;
    const auto observed = findObservedAliases(body);
    const auto escaped = findEscapes(body);
    llvm::DenseSet<Value> canonicalResizes;
    llvm::SmallVector<Operation *> dead;
    for (Operation &operation :
         llvm::make_early_inc_range(body.without_terminator())) {
      Operation *op = &operation;
      if (auto clone = dyn_cast<AtenCloneOp>(op)) {
        propagateClone(clone, shapes, observed);
        continue;
      }
      auto slice = dyn_cast<AtenSliceTensorOp>(op);
      if (!slice && !isResize(op)) {
        continue;
      }
      Value input = op->getOperand(0);
      Value result = op->getResult(0);
      if (observed.contains(input) || observed.contains(result)) {
        continue;
      }
      auto source = dyn_cast<ValueTensorType>(input.getType());
      auto target = dyn_cast<ValueTensorType>(result.getType());
      if (!source || !target || !source.hasSizes() || !target.hasSizes() ||
          source.getOptionalSparsity() || target.getOptionalSparsity()) {
        continue;
      }
      if (slice) {
        // A zero-offset slice with unit step and no truncation preserves
        // strides and storage offset, even for a noncontiguous input.
        if (source == target && !escaped.contains(result) &&
            isFullSlice(slice, source)) {
          forwardInput(op);
        }
        continue;
      }
      const bool inputIsResize = canonicalResizes.contains(input);
      if (!inputIsResize && !hasCanonicalLayout(input)) {
        continue;
      }
      auto shape = shapeList(op);
      if (!shape || observed.contains(shape.getResult()) ||
          isListPotentiallyMutated(shape.getResult())) {
        continue;
      }
      ValueRange dims = shape->getOperands();
      if (source == target && !escaped.contains(result) &&
          matchesInputShape(dims, input, source.getSizes())) {
        forwardInput(op);
        continue;
      }
      if (!proveResize(dims, input, result, shapes, observed)) {
        continue;
      }
      canonicalResizes.insert(result);
      if (inputIsResize) {
        bypassResize(op, input, dead);
      }
    }
    llvm::for_each(dead, [](Operation *op) { op->erase(); });
  }
};
} // namespace

std::unique_ptr<mlir::Pass> kashi::createRedundantResizePass() {
  return std::make_unique<EliminateRedundantResize>();
}
