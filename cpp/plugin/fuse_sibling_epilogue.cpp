/// Merge siblings of reductions or matmuls into their epilogue to enable
/// dispatch fusion.

#include "fuse_sibling_epilogue.h"
#include "optimization_pass.h"

#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "iree/compiler/DispatchCreation/FusionUtils.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

namespace {
using namespace mlir;
using iree_compiler::IREE::Flow::DispatchRegionOp;
using iree_compiler::IREE::Flow::DispatchWorkgroupsOp;
using iree_compiler::IREE::TensorExt::ComputeBarrierEndOp;
using linalg::GenericOp;

bool isAllParallel(GenericOp op) {
  return op.getNumParallelLoops() == op.getNumLoops();
}

/// Return the last elementwise op in root's single-use consumer chain.
/// The chain must stay within the same block and the tail must not have
/// any Linalg consumers. Return an empty GenericOp if no such tail exists.
GenericOp findTail(GenericOp root) {
  GenericOp tail = root;
  while (tail->getNumResults() == 1 && tail->hasOneUse()) {
    auto next = dyn_cast<GenericOp>(*tail->user_begin());
    if (!next || next->getBlock() != root->getBlock() || !isAllParallel(next)) {
      break;
    }
    tail = next;
  }
  // Avoid merging into an intermediate epilogue that feeds another
  // Linalg op, such as the second reduction in LayerNorm to avoid potentially
  // breaking other fusion opportunities. See test "Sibling merges into the last
  // epilogue of a LayerNorm" as an example.
  if (tail == root ||
      llvm::any_of(tail->getUsers(), llvm::IsaPred<linalg::LinalgOp>)) {
    return {};
  }
  return tail;
}

/// Walk backwards from tail through its producer chain to identify values
/// whose shapes match tail's iteration space. Follow only identity indexing
/// maps to guarantee shape equivalence, even when dimensions are dynamic.
/// These values are used to identify siblings that can be merged into tail.
llvm::DenseSet<Value> findValuesShapedLike(GenericOp tail) {
  llvm::DenseSet<Value> values;
  SmallVector<GenericOp> pending{tail};
  while (!pending.empty()) {
    GenericOp op = pending.pop_back_val();
    for (OpOperand *input : op.getDpsInputOperands()) {
      Value value = input->get();
      if (!op.getMatchingIndexingMap(input).isIdentity() ||
          !values.insert(value).second) {
        continue;
      }
      auto producer = value.getDefiningOp<GenericOp>();
      if (producer &&
          producer.getIndexingMapMatchingResult(cast<OpResult>(value))
              .isIdentity()) {
        pending.push_back(producer);
      }
    }
  }
  return values;
}

/// Identify siblings of root that can be merged into tail.
///
/// A sibling must consume a value produced by one of root's upstream
/// producers, but must not be a producer or consumer of root itself.
/// The sibling must be an elementwise op with the same iteration space
/// as tail and must occur before tail in the same block.
///
/// All users of the sibling must follow tail, except for compute barrier
/// markers that can safely be moved after it.
SmallVector<GenericOp> findSiblings(Operation *root, GenericOp tail) {
  BackwardSliceOptions options;
  options.omitBlockArguments = true;
  llvm::SetVector<Operation *> producers;
  if (failed(getBackwardSlice(root, &producers, options))) {
    return {};
  }
  llvm::SetVector<Operation *> dependents;
  getForwardSlice(root, &dependents);

  llvm::DenseSet<Value> tailShaped = findValuesShapedLike(tail);
  // Reading the same value through identity indexing maps guarantees that
  // the sibling and tail have the same iteration space.
  auto readsSharedValue = [&](GenericOp op) {
    return llvm::any_of(op.getDpsInputOperands(), [&](OpOperand *input) {
      return producers.contains(input->get().getDefiningOp()) &&
             tailShaped.contains(input->get()) &&
             op.getMatchingIndexingMap(input).isIdentity();
    });
  };
  DominanceInfo dominance;
  auto isAfterTail = [&](Operation *user) {
    // enclosingOpOk false disallows uses of the sibling within the body of
    // tail, since the merged result will not be available until after the tail.
    return dominance.properlyDominates(tail, user, /* enclosingOpOk */ false);
  };
  // Compute barrier end ops mark values leaving a computation region.
  // They do not modify the tensor or have memory effects, so they can be
  // moved with the sibling as long as all their users follow the tail.
  auto isMovableBarrier = [&](Operation *user) {
    return isa<ComputeBarrierEndOp>(user) &&
           user->getBlock() == tail->getBlock() &&
           llvm::all_of(user->getUsers(), isAfterTail);
  };
  auto usersCanFollowTail = [&](GenericOp op) {
    return llvm::all_of(op->getUsers(), [&](Operation *user) {
      return isAfterTail(user) || isMovableBarrier(user);
    });
  };
  SmallVector<GenericOp> siblings;
  for (auto op : root->getBlock()->getOps<GenericOp>()) {
    if (op->isBeforeInBlock(tail) && isAllParallel(op) &&
        !producers.contains(op) && !dependents.contains(op) &&
        readsSharedValue(op) && usersCanFollowTail(op)) {
      siblings.push_back(op);
    }
  }
  return siblings;
}

/// Check whether merging the sibling into the tail would fit within the
/// dispatch operand limit, assuming the root, merged tail, and consumer chain
/// are considered part of the same fusion group.
///
/// This check is necessary because merging sibling into tail without
/// checking this limit could result in the epilogue tail ending up in
/// a different dispatch than the root along with the sibling, making
/// the plan potentially worse than before the optimization.
///
/// The operands that are counted by the function are inputs: distinct ranked
/// tensors from outside the group, including tensors read inside op bodies,
/// excluding tensor.empty/linalg.fill results, and outputs: results produced by
/// the group that are used outside of it. Mirrors counting logic from
/// https://github.com/iree-org/iree/blob/5332c68297a68fafd596277d7686f91009ebf1cb/compiler/src/iree/compiler/DispatchCreation/FormDispatchRegions.cpp#L229
bool fitsDispatchOperandLimit(GenericOp root, Operation *tail,
                              Operation *sibling) {
  llvm::SetVector<Operation *> group;
  for (Operation *op = root; op != tail; op = *op->user_begin()) {
    group.insert(op);
  }
  group.insert(tail);
  group.insert(sibling);

  llvm::DenseSet<Value> inputs;
  auto visitOperand = [&](OpOperand *operand) {
    Value value = operand->get();
    Operation *producer = value.getDefiningOp();
    if (isa<RankedTensorType>(value.getType()) &&
        !isa_and_nonnull<linalg::FillOp, tensor::EmptyOp>(producer) &&
        !group.contains(producer)) {
      inputs.insert(value);
    }
  };
  size_t results = 0;
  for (Operation *op : group) {
    visitUsedValuesDefinedAbove(op->getRegions(), visitOperand);
    for (OpOperand &operand : op->getOpOperands()) {
      visitOperand(&operand);
    }
    results += llvm::count_if(op->getResults(), [&](Value result) {
      return llvm::any_of(result.getUsers(), [&](Operation *user) {
        return !group.contains(user);
      });
    });
  }
  return inputs.size() + results <=
         static_cast<size_t>(
             iree_compiler::DispatchCreation::kIreeMaxOperandCount);
}

/// Merge a sibling into the tail of a consumer chain, creating a
/// multi-result linalg.generic with the combined operands, indexing maps,
/// and scalar computations of both operations. The merged op returns the
/// tail's results followed by the sibling's.
///
/// For example, consider a residual add followed by normalization, where
/// both the original residual sum and the normalized result are cast to
/// bf16.
///
/// Before:
///
///   #id = affine_map<(d0, d1) -> (d0, d1)>
///
///   // %sum: FP32 residual sum.
///
///   %resid = linalg.generic {
///       indexing_maps = [#id, #id],
///       iterator_types = ["parallel", "parallel"]
///   } ins(%sum : tensor<?x5120xf32>)
///     outs(%empty : tensor<?x5120xbf16>) {
///   ^bb0(%in: f32, %out: bf16):
///     %r = arith.truncf %in : f32 to bf16
///     linalg.yield %r : bf16
///   } -> tensor<?x5120xbf16>
///
///   // Reduction and epilogue operations producing %scaled.
///
///   %normed = linalg.generic {
///       indexing_maps = [#id, #id],
///       iterator_types = ["parallel", "parallel"]
///   } ins(%scaled : tensor<?x5120xf32>)
///     outs(%empty : tensor<?x5120xbf16>) {
///   ^bb0(%in: f32, %out: bf16):
///     %n = arith.truncf %in : f32 to bf16
///     linalg.yield %n : bf16
///   } -> tensor<?x5120xbf16>
///
///   return %resid, %normed : tensor<?x5120xbf16>, tensor<?x5120xbf16>
///
/// After:
///
///   // Residual sum, reduction, and epilogue operations are unchanged.
///
///   %merged:2 = linalg.generic {
///       indexing_maps = [#id, #id, #id, #id],
///       iterator_types = ["parallel", "parallel"]
///   } ins(%scaled, %sum : tensor<?x5120xf32>, tensor<?x5120xf32>)
///     outs(%empty, %empty : tensor<?x5120xbf16>, tensor<?x5120xbf16>) {
///   ^bb0(%in0: f32, %in1: f32, %out0: bf16, %out1: bf16):
///     %n = arith.truncf %in0 : f32 to bf16
///     %r = arith.truncf %in1 : f32 to bf16
///     linalg.yield %n, %r : bf16, bf16
///   } -> (tensor<?x5120xbf16>, tensor<?x5120xbf16>)
///
///   return %merged#1, %merged#0
///       : tensor<?x5120xbf16>, tensor<?x5120xbf16>
GenericOp mergeIntoTail(IRRewriter &rewriter, GenericOp tail,
                        GenericOp sibling) {
  SmallVector<Value> inputs;
  SmallVector<Value> inits;
  SmallVector<AffineMap> inputMaps;
  SmallVector<AffineMap> initMaps;
  SmallVector<Type> resultTypes;
  // Linalg requires all input operands to come before destination operands,
  // so collect them and their indexing maps separately.
  for (GenericOp op : {tail, sibling}) {
    llvm::append_range(inputs, op.getInputs());
    llvm::append_range(inits, op.getOutputs());
    for (OpOperand *input : op.getDpsInputOperands()) {
      inputMaps.push_back(op.getMatchingIndexingMap(input));
    }
    for (OpOperand &init : op.getDpsInitsMutable()) {
      initMaps.push_back(op.getMatchingIndexingMap(&init));
    }
    llvm::append_range(resultTypes, op->getResultTypes());
  }
  auto maps = llvm::to_vector(llvm::concat<AffineMap>(inputMaps, initMaps));

  auto buildBody = [&](OpBuilder &builder, Location loc, ValueRange arguments) {
    ValueRange inputArguments = arguments.take_front(inputs.size());
    ValueRange initArguments = arguments.drop_front(inputs.size());
    SmallVector<Value> yielded;
    for (GenericOp op : {tail, sibling}) {
      const size_t inputCount = op.getInputs().size();
      const size_t initCount = op.getOutputs().size();
      ValueRange oldArguments = op.getBody()->getArguments();
      IRMapping mapping;
      mapping.map(oldArguments.take_front(inputCount),
                  inputArguments.take_front(inputCount));
      mapping.map(oldArguments.drop_front(inputCount),
                  initArguments.take_front(initCount));
      inputArguments = inputArguments.drop_front(inputCount);
      initArguments = initArguments.drop_front(initCount);
      for (Operation &bodyOp : op.getBody()->without_terminator()) {
        builder.clone(bodyOp, mapping);
      }
      for (Value value : op.getBody()->getTerminator()->getOperands()) {
        yielded.push_back(mapping.lookupOrDefault(value));
      }
    }
    linalg::YieldOp::create(builder, loc, yielded);
  };

  rewriter.setInsertionPoint(tail);
  // Both ops have the same iteration space and only parallel iterators,
  // so we can reuse the tail's iterator types.
  auto merged = GenericOp::create(
      rewriter, rewriter.getFusedLoc({tail.getLoc(), sibling.getLoc()}),
      resultTypes, inputs, inits, maps, tail.getIteratorTypesArray(),
      buildBody);
  // Move compute barriers after the merged op to preserve SSA dominance.
  // The earlier analysis ensures that all barrier users follow the tail.
  for (Operation *user : sibling->getUsers()) {
    if (isa<ComputeBarrierEndOp>(user) &&
        user->getBlock() == merged->getBlock() &&
        user->isBeforeInBlock(merged)) {
      rewriter.moveOpAfter(user, merged);
    }
  }
  const unsigned tailResults = tail->getNumResults();
  rewriter.replaceOp(tail, merged->getResults().take_front(tailResults));
  rewriter.replaceOp(sibling, merged->getResults().drop_front(tailResults));
  return merged;
}

struct FuseSiblingEpilogue final
    : kashi::OptimizationPass<FuseSiblingEpilogue> {
  explicit FuseSiblingEpilogue(std::uint64_t *applications = nullptr)
      : OptimizationPass(applications) {}
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseSiblingEpilogue)

  StringRef getArgument() const override {
    return "kashi-fuse-sibling-epilogue";
  }
  StringRef getDescription() const override {
    return "Merge elementwise siblings of a reduction into its epilogue";
  }
  void runOnOperation() override {
    SmallVector<GenericOp> roots;
    getOperation().walk([&](GenericOp op) {
      if (op.getNumReductionLoops() > 0 &&
          !op->getParentOfType<DispatchRegionOp>() &&
          !op->getParentOfType<DispatchWorkgroupsOp>()) {
        roots.push_back(op);
      }
    });
    IRRewriter rewriter(&getContext());
    for (GenericOp root : roots) {
      GenericOp tail = findTail(root);
      if (!tail) {
        continue;
      }
      for (GenericOp sibling : findSiblings(root, tail)) {
        if (!fitsDispatchOperandLimit(root, tail, sibling)) {
          break;
        }
        tail = mergeIntoTail(rewriter, tail, sibling);
        recordApplication();
      }
    }
  }
};
} // namespace

std::unique_ptr<mlir::Pass>
kashi::createFuseSiblingEpiloguePass(std::uint64_t *applications) {
  return std::make_unique<FuseSiblingEpilogue>(applications);
}
