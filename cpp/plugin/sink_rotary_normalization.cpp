#include "../lib/iree_dtype_cast.h"
#include "fuse_whole_head_rope.h"
#include "torch_ir_utils.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace {
using namespace mlir;
using namespace mlir::torch::Torch;
using namespace kashi::torch_ir;

/// Match the last-axis FP32 RMSNorm chain, leaving a strided input's copy in
/// place. Return the operations in use-before-definition order for sinking.
SmallVector<Operation *, 10> normChain(Value normalized) {
  auto type = dyn_cast<ValueTensorType>(normalized.getType());
  if (!type || !type.hasSizes() || type.getSizes().size() != 3 ||
      !type.hasDtype() || !type.getDtype().isBF16()) {
    return {};
  }
  auto cast = normalized.getDefiningOp<AtenToDtypeOp>();
  auto weighted =
      (cast ? cast.getSelf() : normalized).getDefiningOp<AtenMulTensorOp>();
  if (!weighted) {
    return {};
  }
  // vLLM's plain RMSNorm rounds to the BF16 weight dtype before scaling.
  // Gemma-style normalization does the multiply in FP32 and rounds after it.
  auto beforeWeight = weighted.getSelf().getDefiningOp<AtenToDtypeOp>();
  if (static_cast<bool>(cast) == static_cast<bool>(beforeWeight) ||
      !kashi::isLayoutPreservingDtypeCast(cast ? cast : beforeWeight,
                                          type.getDtype())) {
    return {};
  }
  auto scaled = (cast ? weighted.getSelf() : beforeWeight.getSelf())
                    .getDefiningOp<AtenMulTensorOp>();
  auto inv =
      scaled ? scaled.getOther().getDefiningOp<AtenRsqrtOp>() : AtenRsqrtOp{};
  auto add =
      inv ? inv.getSelf().getDefiningOp<AtenAddScalarOp>() : AtenAddScalarOp{};
  auto mean =
      add ? add.getSelf().getDefiningOp<AtenMeanDimOp>() : AtenMeanDimOp{};
  auto power = mean ? mean.getSelf().getDefiningOp<AtenPowTensorScalarOp>()
                    : AtenPowTensorScalarOp{};
  if (!power || power.getSelf() != scaled.getSelf()) {
    return {};
  }
  auto dims = mean.getDim().getDefiningOp<PrimListConstructOp>();
  if (!dims || dims->getNumOperands() != 1 ||
      normalizeAxis(dims->getOperand(0), 3) != 2 ||
      isListPotentiallyMutated(mean.getDim())) {
    return {};
  }
  SmallVector<Operation *, 10> chain{weighted, scaled, inv, add, mean, power};
  chain.push_back(cast ? cast.getOperation() : beforeWeight.getOperation());
  // In the dense case, carry the widening cast into the segment so the GPU
  // can read BF16 directly. Never cross into a strided driver's _to_copy.
  auto appendPromotion = [&](Value value) {
    auto widen = value.getDefiningOp<AtenToDtypeOp>();
    if (widen &&
        kashi::isLayoutPreservingDtypeCast(
            widen, Float32Type::get(normalized.getContext())) &&
        !llvm::is_contained(chain, widen.getOperation())) {
      chain.push_back(widen);
    }
  };
  appendPromotion(scaled.getSelf());
  if (auto gain = weighted.getOther().getDefiningOp<AtenAddScalarOp>()) {
    chain.push_back(gain);
    appendPromotion(gain.getSelf());
  }
  return chain;
}

/// Move normalization to the first rotary read without delaying another user.
void sinkNormalization(AtenAddTensorOp rotated,
                       const llvm::DenseSet<Value> &observed) {
  auto direct = rotated.getSelf().getDefiningOp<AtenMulTensorOp>();
  auto sign = rotated.getOther().getDefiningOp<AtenWhereSelfOp>();
  auto cross = sign ? sign.getOther().getDefiningOp<AtenMulTensorOp>()
                    : AtenMulTensorOp{};
  auto partner = cross ? cross.getSelf().getDefiningOp<AtenIndexSelectOp>()
                       : AtenIndexSelectOp{};
  if (!direct || !partner || partner.getSelf() != direct.getSelf()) {
    return;
  }
  Value normalized = direct.getSelf();
  Operation *first = direct;
  for (Operation *user : normalized.getUsers()) {
    if (user->getBlock() != rotated->getBlock()) {
      return;
    }
    if (user != direct && user != partner) {
      auto tail = dyn_cast<AtenWhereSelfOp>(user);
      if (!tail || tail.getSelf() != rotated.getResult() ||
          tail.getOther() != normalized) {
        return;
      }
    }
    if (user->isBeforeInBlock(first)) {
      first = user;
    }
  }
  auto chain = normChain(normalized);
  if (chain.empty()) {
    return;
  }
  llvm::SmallPtrSet<Operation *, 10> members(chain.begin(), chain.end());
  for (Operation *op : chain) {
    if (llvm::any_of(op->getOperands(),
                     [&](Value v) { return observed.contains(v); }) ||
        llvm::any_of(op->getResults(), [&](Value v) {
          return observed.contains(v) ||
                 llvm::any_of(v.getUsers(), [&](Operation *user) {
                   return !members.contains(user) &&
                          (user->getBlock() != first->getBlock() ||
                           user->isBeforeInBlock(first));
                 });
        })) {
      return;
    }
  }
  // Traverse in original topological order, which also handles shared inputs.
  llvm::sort(chain,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  for (Operation *op : chain) {
    op->moveBefore(first);
  }
}

struct SinkRotaryNormalization final
    : PassWrapper<SinkRotaryNormalization, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SinkRotaryNormalization)

  /// Identify the pre-partition pass in the checkpoint pipeline.
  StringRef getArgument() const override {
    return "kashi-sink-rotary-normalization";
  }
  /// Describe which producer is moved across the outlining cuts.
  StringRef getDescription() const override {
    return "Place RMS normalization next to its whole-head rotary consumers";
  }
  /// Inspect straight-line Torch functions only, so moved operands dominate.
  void runOnOperation() override {
    for (auto function : getOperation().getOps<func::FuncOp>()) {
      auto *body = getStraightLineBody(function);
      if (!body) {
        continue;
      }
      auto rotations = llvm::to_vector(body->getOps<AtenAddTensorOp>());
      if (!rotations.empty()) {
        auto observed = findObservedAliases(*body);
        for (auto rotated : rotations) {
          sinkNormalization(rotated, observed);
        }
      }
    }
  }
};
} // namespace

std::unique_ptr<mlir::Pass> kashi::createSinkRotaryNormalizationPass() {
  return std::make_unique<SinkRotaryNormalization>();
}
