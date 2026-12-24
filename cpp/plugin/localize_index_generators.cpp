#include "localize_index_generators.h"
#include "../lib/iree_boundary.h"
#include "torch_ir_utils.h"

#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringSwitch.h"

namespace {
using namespace mlir;
using namespace mlir::torch::Torch;
using namespace kashi::torch_ir;

/// Scalar constants dominate every clone; tensor literals are not scalar
/// leaves.
bool isScalarConstant(Operation *op) {
  return op && isa<ConstantIntOp, ConstantFloatOp, ConstantBoolOp,
                   ConstantNoneOp, ConstantDeviceOp>(op);
}

/// Only deterministic, non-aliasing recipes qualify. ReadOnly alone would also
/// admit random factories and reads of runtime tensors, which cannot be copied.
bool isGeneratorOperation(Operation *op) {
  return llvm::StringSwitch<bool>(op->getName().getStringRef())
      .Case("torch.aten.arange.start_step", true)
      .Cases({"torch.aten.add.Scalar", "torch.aten.add.Tensor",
              "torch.aten.sub.Scalar", "torch.aten.sub.Tensor"},
             true)
      .Cases(
          {"torch.aten.mul.Scalar", "torch.aten.mul.Tensor", "torch.aten.neg"},
          true)
      .Cases({"torch.aten.remainder.Scalar", "torch.aten.floor_divide.Scalar",
              "torch.aten.clamp_min", "torch.aten.clamp_max"},
             true)
      .Cases({"torch.aten.eq.Scalar", "torch.aten.ne.Scalar",
              "torch.aten.lt.Scalar", "torch.aten.le.Scalar",
              "torch.aten.gt.Scalar", "torch.aten.ge.Scalar"},
             true)
      .Cases({"torch.aten.bitwise_and.Tensor", "torch.aten.bitwise_or.Tensor",
              "torch.aten.bitwise_xor.Tensor", "torch.aten.bitwise_not"},
             true)
      .Case("torch.aten.where.self", true)
      .Default(false);
}

/// Prove a closed generator DAG once and memoize clones within a local run.
/// This changes placement only: scalar constants, types and operations retain
/// their exact original values, including stepped ranges and signed arithmetic.
class Generators {
public:
  /// Keep the original block and its mutation/identity observations in scope.
  Generators(Block &body, const llvm::DenseSet<Value> &observed)
      : body(body), observed(observed) {}

  /// Reject runtime dependencies, unknown extents, aliases and observed
  /// tensors.
  bool contains(Value value) {
    if (auto found = proven.find(value); found != proven.end()) {
      return found->second;
    }
    auto type = dyn_cast<ValueTensorType>(value.getType());
    Operation *op = value.getDefiningOp();
    bool valid = type && type.hasSizes() && type.getSizes().size() == 1 &&
                 type.getSizes()[0] != kUnknownSize && type.hasDtype() &&
                 isa<IntegerType>(type.getDtype()) && op &&
                 op->getBlock() == &body && op->getNumResults() == 1 &&
                 op->getNumRegions() == 0 && !observed.contains(value) &&
                 isGeneratorOperation(op);
    if (valid) {
      valid = llvm::all_of(op->getOperands(), [&](Value operand) {
        return isScalarConstant(operand.getDefiningOp()) || contains(operand);
      });
    }
    proven[value] = valid;
    return valid;
  }

  /// Reuse an original generator only when all its tensor inputs are local too.
  void remember(Value value) {
    auto *op = value.getDefiningOp();
    if (llvm::all_of(op->getOperands(), [&](Value operand) {
          return isScalarConstant(operand.getDefiningOp()) ||
                 local.lookupOrNull(operand) == operand;
        })) {
      local.map(value, value);
    }
  }

  /// Clone dependencies in definition-before-use order, sharing common roots.
  Value materialize(Value value, OpBuilder &builder) {
    if (Value existing = local.lookupOrNull(value)) {
      return existing;
    }
    auto *op = value.getDefiningOp();
    for (Value operand : op->getOperands()) {
      if (!isScalarConstant(operand.getDefiningOp())) {
        materialize(operand, builder);
      }
    }
    builder.clone(*op, local);
    return local.lookup(value);
  }

  /// A possible driver boundary ends the run; never share clones across it.
  void endRun() { local.clear(); }

private:
  Block &body;
  const llvm::DenseSet<Value> &observed;
  llvm::DenseMap<Value, bool> proven;
  IRMapping local;
};

/// Before (abridged Torch IR):
///   %lanes = torch.aten.arange.start_step %zero, %width, %one, ...
///   %indices = torch.aten.remainder.Scalar %lanes, %period
///   %a = torch.aten.index_select %x, %axis, %indices
///   torch.operator "some.driver.boundary"(%a)
///   %b = torch.aten.index_select %y, %axis, %indices
///
/// After:
///   %lanes = torch.aten.arange.start_step %zero, %width, %one, ...
///   %indices = torch.aten.remainder.Scalar %lanes, %period
///   %a = torch.aten.index_select %x, %axis, %indices
///   torch.operator "some.driver.boundary"(%a)
///   %local_lanes = torch.aten.arange.start_step %zero, %width, %one, ...
///   %local_indices = torch.aten.remainder.Scalar %local_lanes, %period
///   %b = torch.aten.index_select %y, %axis, %local_indices
///
/// After subsequent IREE fusion (zero-based range and positive period shown):
///   %b = linalg.generic ... ins(%y : tensor<?x?xf32>) outs(%dst : ...) {
///     %row = linalg.index 0 : index
///     %lane = linalg.index 1 : index
///     %lane64 = arith.index_cast %lane : index to i64
///     %index64 = arith.remsi %lane64, %period_i64 : i64
///     %index = arith.index_cast %index64 : i64 to index
///     %v = tensor.extract %y[%row, %index] : tensor<?x?xf32>
///     linalg.yield %v : f32
///   } -> tensor<?x?xf32>
///
/// There is no index tensor input or separately stored index array in this
/// fused region. A local comparison/where chain similarly becomes scalar
/// arith.cmpi/arith.select instructions, not a stored boolean mask. The exact
/// scalar lowering is IREE's responsibility; this pass preserves the recipe.
///
/// Outlining no longer exports %indices from a's segment to b's. IREE can
/// scalarize each local recipe from linalg.index instead of launching a kernel
/// to materialize an index/mask array. This pass does not create dispatches or
/// assume any rotary pairing formula, channel width, model or head count.
///
/// We deliberately clone rather than move shared producers: earlier consumers
/// and returned tensors must remain valid. Only dead original generators are
/// erased. Unknown extents, runtime inputs, random operations, and tensors seen
/// through mutation/identity observers keep their original producer and uses.
void localize(Block &body, std::uint64_t *applications) {
  auto observed = findObservedAliases(body);
  Generators generators(body, observed);
  for (Operation &op : llvm::make_early_inc_range(body.without_terminator())) {
    if (isScalarConstant(&op)) {
      continue;
    }
    if (op.getNumResults() == 1 && generators.contains(op.getResult(0))) {
      generators.remember(op.getResult(0));
      continue;
    }
    // This is deliberately more conservative than partitioning. Dense views
    // and numeric casts may stay in a segment, but treating them as possible
    // cuts here only creates local duplicates that IREE can CSE after
    // outlining. Allocations/copies are driver cuts even when their result is a
    // value.
    if (!op.hasTrait<mlir::torch::Torch::OpTrait::HasValueSemantics>() ||
        kashi::isExplicitBoundary(op.getName().getStringRef())) {
      generators.endRun();
      continue;
    }
    OpBuilder builder(&op);
    bool changed = false;
    for (OpOperand &operand : op.getOpOperands()) {
      if (generators.contains(operand.get())) {
        Value replacement = generators.materialize(operand.get(), builder);
        changed |= replacement != operand.get();
        operand.set(replacement);
      }
    }
    if (changed && applications) {
      ++*applications;
    }
  }
  // All matched operations are deterministic and non-aliasing. Unlike a blanket
  // DCE, this cleanup cannot erase an unknown effectful Torch operation.
  // Block has native intrusive-list reverse iterators. Reversing an
  // iterator_range instead would retain a base pointing at the erased node.
  for (Operation &op : llvm::make_early_inc_range(llvm::reverse(body))) {
    if (op.getNumResults() == 1 && op.getResult(0).use_empty() &&
        generators.contains(op.getResult(0))) {
      op.erase();
    }
  }
}

struct LocalizeIndexGenerators final
    : PassWrapper<LocalizeIndexGenerators, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LocalizeIndexGenerators)

  /// Share the optional counter with the compiler's optimization report.
  explicit LocalizeIndexGenerators(std::uint64_t *applications)
      : applications(applications) {}

  std::uint64_t *applications;

  /// Name the pass selected before ROCm segment outlining.
  StringRef getArgument() const override {
    return "kashi-localize-index-generators";
  }
  /// Describe the pure generator placement proof, not a model-specific rewrite.
  StringRef getDescription() const override {
    return "Localize constant-only integer/bool generators for scalar fusion";
  }
  /// Straight-line SSA is required to place each clone after its driver cuts.
  void runOnOperation() override {
    for (auto function : getOperation().getOps<func::FuncOp>()) {
      if (auto *body = getStraightLineBody(function)) {
        localize(*body, applications);
      }
    }
  }
};
} // namespace

std::unique_ptr<mlir::Pass>
kashi::createLocalizeIndexGeneratorsPass(std::uint64_t *applications) {
  return std::make_unique<LocalizeIndexGenerators>(applications);
}
