#include "sink_rotary_normalization.h"
#include "../lib/iree_dtype_cast.h"
#include "optimization_pass.h"
#include "torch_ir_utils.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace {
using namespace mlir;
using namespace mlir::torch::Torch;
using namespace kashi::torch_ir;

/// Collect normalization-shaped producers of a [tokens, heads, channels]
/// BF16 result. Only the last (channel) axis may be reduced. This scheduling
/// match need not prove the exact RMSNorm formula: it moves operations without
/// changing them; the later Linalg fusion pass checks the numerical recipe.
/// Do not collect driver-side _to_copy conversions, which may handle strides.
/// The caller restores original block order before moving the collected ops.
/// Set shapeSource only when broadcasting cannot change the raw head shape.
SmallVector<Operation *, 10> normChain(Value normalized, Value &shapeSource) {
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
  // Carry dense widening casts with normalization so the compiled segment
  // reads BF16 directly. Never cross into a strided driver's _to_copy.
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
  auto wideType = dyn_cast<ValueTensorType>(scaled.getSelf().getType());
  auto gainType = dyn_cast<ValueTensorType>(weighted.getOther().getType());
  bool keepdim;
  if (wideType && wideType.hasSizes() &&
      wideType.getSizes() == type.getSizes() && gainType &&
      gainType.hasSizes() && gainType.getSizes().size() == 1 &&
      type.getSizes().back() > 0 &&
      gainType.getSizes().front() == type.getSizes().back() &&
      matchPattern(mean.getKeepdim(), m_TorchConstantBool(&keepdim)) &&
      keepdim) {
    // A last-axis, keepdim reduction and channel-only gain preserve every
    // extent. Read metadata before widening so its user cannot pin the cast.
    shapeSource = scaled.getSelf();
    auto widen = shapeSource.getDefiningOp<AtenToDtypeOp>();
    if (widen && llvm::is_contained(chain, widen.getOperation())) {
      shapeSource = widen.getSelf();
    }
  }
  return chain;
}

/// Move normalization to the first rotary read without delaying another user.
///
/// Computing normalization before an unrelated factor lookup can
/// put it in a different compiled segment: the lookup can remain in the
/// Python driver and split the graph. Move the matched producers next to
/// their rotary readers before partitioning; see specs/partitioning.md.
/// Size-only readers use the raw head's identical shape, not its elements.
/// Unlike an earlier data reader, they need not force normalized storage.
///
/// Before (abridged Torch IR; scalar/default operands omitted):
/// \code
///   %wide = torch.aten.to.dtype %raw, %f32, ...
///   %squares = torch.aten.pow.Tensor_Scalar %wide, %two
///   %mean = torch.aten.mean.dim %squares, %axes, %keep, ...
///   %biased = torch.aten.add.Scalar %mean, %epsilon, ...
///   %inverse = torch.aten.rsqrt %biased
///   %scaled = torch.aten.mul.Tensor %wide, %inverse
///   %weighted = torch.aten.mul.Tensor %scaled, %gain
///   %normalized = torch.aten.to.dtype %weighted, %bf16, ...
///   %factors = torch.aten.index.Tensor %cache, %positions
///   %partner = torch.aten.index_select %normalized, %axis, %partner_ids
///   ... // Rotate using normalized, partner, and factors.
/// After:
///   %factors = torch.aten.index.Tensor %cache, %positions
///   %wide = torch.aten.to.dtype %raw, %f32, ...
///   %squares = torch.aten.pow.Tensor_Scalar %wide, %two
///   %mean = torch.aten.mean.dim %squares, %axes, %keep, ...
///   %biased = torch.aten.add.Scalar %mean, %epsilon, ...
///   %inverse = torch.aten.rsqrt %biased
///   %scaled = torch.aten.mul.Tensor %wide, %inverse
///   %weighted = torch.aten.mul.Tensor %scaled, %gain
///   %normalized = torch.aten.to.dtype %weighted, %bf16, ...
///   %partner = torch.aten.index_select %normalized, %axis, %partner_ids
///   ... // The same rotation arithmetic, without an intervening lookup cut.
/// \endcode
/// Here raw and normalized have shape [T,H,D]: T tokens, H heads per token,
/// D channels per head. The example uses FP32 gain[D], %two = 2, %axes = [-1],
/// %keep = true, and %axis = -1; the inverse therefore broadcasts from
/// [T,H,1] across each head's D components. %f32/%bf16 select 32-bit float or
/// bfloat16 output, epsilon is the source's stabilizing scalar, and partner_ids
/// supplies one source-channel index per output channel. No dimension or
/// epsilon value is chosen by this scheduling pass.
///
/// Reuse exactly the original operations and their order, including whether
/// BF16 rounding happens before or after gain multiplication. Reject inputs
/// or results with observed storage-sharing behavior (mutation or identity
/// observers), and any other user that would precede a delayed definition.
/// Moving only within a straight-line block preserves operand availability.
/// This target-independent move enables fusion but does not itself merge
/// segments, remove the lookup, or assign GPU threads.
bool sinkNormalization(AtenAddTensorOp rotated,
                       const llvm::DenseSet<Value> &observed) {
  auto direct = rotated.getSelf().getDefiningOp<AtenMulTensorOp>();
  auto sign = rotated.getOther().getDefiningOp<AtenWhereSelfOp>();
  auto cross = sign ? sign.getOther().getDefiningOp<AtenMulTensorOp>()
                    : AtenMulTensorOp{};
  auto partner = cross ? cross.getSelf().getDefiningOp<AtenIndexSelectOp>()
                       : AtenIndexSelectOp{};
  if (!direct || !partner || partner.getSelf() != direct.getSelf()) {
    return false;
  }
  Value normalized = direct.getSelf();
  Value shapeSource;
  auto chain = normChain(normalized, shapeSource);
  if (chain.empty()) {
    return false;
  }
  llvm::SmallPtrSet<Operation *, 4> shapeQueries;
  Operation *first = direct;
  for (Operation *user : normalized.getUsers()) {
    if (user->getBlock() != rotated->getBlock()) {
      return false;
    }
    if (shapeSource && isa<AtenSizeOp, AtenSizeIntOp>(user)) {
      shapeQueries.insert(user);
      continue;
    }
    if (user != direct && user != partner) {
      auto tail = dyn_cast<AtenWhereSelfOp>(user);
      if (!tail || tail.getSelf() != rotated.getResult() ||
          tail.getOther() != normalized) {
        return false;
      }
    }
    if (user->isBeforeInBlock(first)) {
      first = user;
    }
  }
  llvm::SmallPtrSet<Operation *, 10> members(chain.begin(), chain.end());
  for (Operation *op : chain) {
    if (llvm::any_of(op->getOperands(),
                     [&](Value v) { return observed.contains(v); }) ||
        llvm::any_of(op->getResults(), [&](Value v) {
          return observed.contains(v) ||
                 llvm::any_of(v.getUsers(), [&](Operation *user) {
                   return !members.contains(user) &&
                          !shapeQueries.contains(user) &&
                          (user->getBlock() != first->getBlock() ||
                           user->isBeforeInBlock(first));
                 });
        })) {
      return false;
    }
  }
  bool changed = false;
  for (Operation *query : shapeQueries) {
    if (query->getOperand(0) != shapeSource) {
      query->setOperand(0, shapeSource);
      changed = true;
    }
  }
  // Traverse in original topological order, which also handles shared inputs.
  llvm::sort(chain,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  // Already contiguous producers need no move. Moving them one at a time
  // would temporarily reorder the chain without changing its final position.
  Operation *next = first;
  bool contiguous = true;
  for (Operation *op : llvm::reverse(chain)) {
    if (op->getNextNode() != next) {
      contiguous = false;
      break;
    }
    next = op;
  }
  if (!contiguous) {
    for (Operation *op : chain) {
      op->moveBefore(first);
    }
    changed = true;
  }
  return changed;
}

struct SinkRotaryNormalization final
    : kashi::OptimizationPass<SinkRotaryNormalization> {
  explicit SinkRotaryNormalization(std::uint64_t *applications = nullptr)
      : OptimizationPass(applications) {}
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
          recordApplication(sinkNormalization(rotated, observed));
        }
      }
    }
  }
};
} // namespace

std::unique_ptr<mlir::Pass>
kashi::createSinkRotaryNormalizationPass(std::uint64_t *applications) {
  return std::make_unique<SinkRotaryNormalization>(applications);
}
