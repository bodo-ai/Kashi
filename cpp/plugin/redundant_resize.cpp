#include "redundant_resize.h"

#include <cstdint>
#include <optional>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

namespace {
using namespace mlir;
using namespace mlir::torch::Torch;
namespace TorchTraits = mlir::torch::Torch::OpTrait;

/// Read a constant Torch integer without evaluating arbitrary IR.
std::optional<int64_t> constantInt(Value value) {
  if (auto constant = value.getDefiningOp<ConstantIntOp>()) {
    return constant.getValueAttr().getInt();
  }
  return std::nullopt;
}

/// Normalize a constant axis and reject indices outside the rank.
std::optional<int64_t> axis(Value value, int64_t rank) {
  auto dim = constantInt(value);
  if (!dim || *dim < -rank || *dim >= rank) {
    return std::nullopt;
  }
  return *dim < 0 ? *dim + rank : *dim;
}

/// Check whether the size query names the same tensor and axis.
bool isSizeOf(AtenSizeIntOp size, Value input, int64_t dim, int64_t rank) {
  return size && size.getSelf() == input && axis(size.getDim(), rank) == dim;
}

/// Recognize reshape and view operations eligible for analysis.
bool isResize(Operation *op) {
  return op && isa<AtenReshapeOp, AtenViewOp>(op);
}

/// Recognize producers of standard row-major strides: the last axis has
/// stride 1, and each preceding stride multiplies the next stride by the
/// next axis's size (using 1 for a zero size).
bool hasCanonicalLayout(Value input) {
  if (input.getDefiningOp<ValueTensorLiteralOp>()) {
    return true;
  }
  // clone(contiguous_format) allocates canonical strides. In contrast,
  // contiguous() may return its input with arbitrary singleton strides.
  constexpr int64_t contiguousFormat = 0;
  auto clone = input.getDefiningOp<AtenCloneOp>();
  return clone && isa<ValueTensorType>(clone.getSelf().getType()) &&
         constantInt(clone.getMemoryFormat()) == contiguousFormat;
}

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

/// Compute a static element count without overflowing.
std::optional<int64_t> staticElementCount(ArrayRef<int64_t> sizes) {
  int64_t count = 1;
  for (int64_t size : sizes) {
    if (size == kUnknownSize || llvm::MulOverflow(count, size, count)) {
      return std::nullopt;
    }
  }
  return count;
}

/// Multiply matching positive literal extents (rank zero has one element).
std::optional<int64_t> checkedExplicitExtentProduct(ValueRange dims,
                                                    ArrayRef<int64_t> sizes) {
  int64_t count = 1;
  for (auto [extent, size] : llvm::zip_equal(dims, sizes)) {
    if (size <= 0 || constantInt(extent) != size ||
        llvm::MulOverflow(count, size, count)) {
      return std::nullopt;
    }
  }
  return count;
}

/// Prove an explicit, nonempty reshape preserves the element count.
bool isStaticResize(ValueRange dims, ValueTensorType source,
                    ValueTensorType target) {
  const auto count = checkedExplicitExtentProduct(dims, target.getSizes());
  return count && count == staticElementCount(source.getSizes());
}

struct SymbolicShape {
  Value symbol;
  int64_t leadingScale;
  int64_t elementScale;
};
using SymbolicShapes = llvm::DenseMap<Value, SymbolicShape>;

/// Read a binding with a symbolic leading axis and a positive static tail.
std::optional<SymbolicShape> boundShape(BindSymbolicShapeOp binding) {
  auto type = cast<ValueTensorType>(binding.getOperand().getType());
  if (!type.hasSizes() || type.getSizes().empty() || type.getSizes()[0] >= 0) {
    return std::nullopt;
  }
  auto sizes = type.getSizes();
  auto map = binding.getShapeExpressions().getValue();
  if (map.getNumResults() != sizes.size()) {
    return std::nullopt;
  }
  auto symbol = dyn_cast<AffineSymbolExpr>(map.getResult(0));
  auto tail = staticElementCount(sizes.drop_front());
  if (!symbol || !tail || *tail <= 0) {
    return std::nullopt;
  }
  for (auto [expr, size] :
       llvm::zip_equal(map.getResults().drop_front(), sizes.drop_front())) {
    auto constant = dyn_cast<AffineConstantExpr>(expr);
    if (!constant || constant.getValue() != size) {
      return std::nullopt;
    }
  }
  return SymbolicShape{binding.getShapeSymbols()[symbol.getPosition()], 1,
                       *tail};
}

/// Consume shape bindings before alias and liveness analysis.
SymbolicShapes takeBoundShapes(Block &body) {
  SymbolicShapes shapes;
  for (auto binding :
       llvm::make_early_inc_range(body.getOps<BindSymbolicShapeOp>())) {
    if (auto fact = boundShape(binding)) {
      shapes.try_emplace(binding.getOperand(), *fact);
    }
    binding.erase();
  }
  return shapes;
}

/// Check exact element counts for a dynamic leading axis and static tail.
std::optional<SymbolicShape>
symbolicResize(ValueRange dims, Value input, ValueTensorType target,
               const SymbolicShapes &shapes,
               const llvm::DenseSet<Value> &observed) {
  auto fact = shapes.find(input);
  auto sizes = target.getSizes();
  if (fact == shapes.end() || sizes.empty() || sizes.front() >= 0) {
    return std::nullopt;
  }
  // Only the leading axis can be dynamic. The tail must match the
  // executable shape list, not just the result type.
  const auto tail =
      checkedExplicitExtentProduct(dims.drop_front(), sizes.drop_front());
  // The source has elementScale * symbol elements. Dividing the
  // coefficient by the target tail must be exact for every symbol value.
  if (!tail || fact->second.elementScale % *tail != 0) {
    return std::nullopt;
  }
  const int64_t scale = fact->second.elementScale / *tail;
  // A leading -1 infers scale * symbol. An explicit size query instead
  // needs to prove that same extent, and cannot read an observed alias.
  if (constantInt(dims.front()) != -1) {
    auto query = dims.front().getDefiningOp<AtenSizeIntOp>();
    if (!query || observed.contains(query.getSelf())) {
      return std::nullopt;
    }
    auto queried = shapes.find(query.getSelf());
    if (queried == shapes.end()) {
      return std::nullopt;
    }
    auto queriedType = cast<ValueTensorType>(query.getSelf().getType());
    const auto rank = static_cast<int64_t>(queriedType.getSizes().size());
    if (axis(query.getDim(), rank) != 0 ||
        queried->second.symbol != fact->second.symbol ||
        queried->second.leadingScale != scale) {
      return std::nullopt;
    }
  }
  // Empty canonical tensors keep their strides for an unchanged shape and
  // receive canonical strides otherwise. The positive tail also makes -1
  // unambiguous when the symbolic extent is zero.
  return SymbolicShape{fact->second.symbol, scale, fact->second.elementScale};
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
  auto dim = axis(slice.getDim(), rank);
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

/// Identify tensors and containers that can carry aliases.
bool mayCarryAlias(Type type) {
  return isa<BaseTensorType, AnyType, DictType, ListType, OptionalType,
             mlir::torch::Torch::TupleType, UnionType>(type);
}

/// Find values whose aliases can reach a mutation or identity observer.
llvm::DenseSet<Value> findObservedAliases(Block &body) {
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

// Before: the reshape result is consumed by neg and does not escape.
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

  /// Analyze straight-line functions without nested regions.
  void runOnOperation() override {
    for (auto function : getOperation().getOps<func::FuncOp>()) {
      if (!function.getBody().hasOneBlock()) {
        continue;
      }
      Block &body = function.front();
      if (llvm::any_of(body.without_terminator(),
                       [](Operation &op) { return op.getNumRegions() != 0; })) {
        continue;
      }
      rewriteResizes(body);
    }
    // Remove any remaining symbolic shape bindings and unused symbols.
    getOperation().walk([](BindSymbolicShapeOp binding) { binding.erase(); });
    getOperation().walk([](SymbolicIntOp symbol) {
      if (symbol->use_empty()) {
        symbol.erase();
      }
    });
  }

  /// Find values that can expose tensor metadata to callers.
  static llvm::DenseSet<Value> findEscapes(Block &body) {
    // Python can observe separate metadata on returned views, even when
    // the view and its input have identical strides and share storage.
    llvm::DenseSet<Value> escaped;
    auto outputs = body.getTerminator()->getOperands();
    escaped.insert(outputs.begin(), outputs.end());
    for (Operation &op : llvm::reverse(body.without_terminator())) {
      if (!op.hasTrait<TorchTraits::HasValueSemantics>() &&
          llvm::any_of(op.getResults(),
                       [&](Value v) { return escaped.contains(v); })) {
        auto operands = op.getOperands();
        escaped.insert(operands.begin(), operands.end());
      }
    }
    return escaped;
  }

  /// Fold identities and collapse chains while keeping live intermediates.
  static void rewriteResizes(Block &body) {
    auto shapes = takeBoundShapes(body);
    const auto observed = findObservedAliases(body);
    const auto escaped = findEscapes(body);
    llvm::DenseSet<Value> canonicalResizes;
    llvm::SmallVector<Operation *> dead;
    for (Operation &operation :
         llvm::make_early_inc_range(body.without_terminator())) {
      Operation *op = &operation;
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
      auto shape = op->getOperand(1).getDefiningOp<PrimListConstructOp>();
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
      if (source.getOptionalDtype() != target.getOptionalDtype() ||
          dims.size() != target.getSizes().size()) {
        continue;
      }
      if (!isStaticResize(dims, source, target)) {
        auto fact = symbolicResize(dims, input, target, shapes, observed);
        if (!fact) {
          continue;
        }
        shapes.insert_or_assign(result, *fact);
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
