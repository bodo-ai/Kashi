#include "fuse_sibling_epilogue.h"

#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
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

constexpr size_t kMaxDispatchOperands = 16;

bool isAllParallel(GenericOp op) {
  return op.getNumParallelLoops() == op.getNumLoops();
}

GenericOp findTail(GenericOp root) {
  GenericOp tail = root;
  while (tail->getNumResults() == 1 && tail->hasOneUse()) {
    auto next = dyn_cast<GenericOp>(*tail->user_begin());
    if (!next || next->getBlock() != root->getBlock() || !isAllParallel(next)) {
      break;
    }
    tail = next;
  }
  if (tail == root ||
      llvm::any_of(tail->getUsers(), llvm::IsaPred<linalg::LinalgOp>)) {
    return {};
  }
  return tail;
}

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
  auto readsSharedValue = [&](GenericOp op) {
    return llvm::any_of(op.getDpsInputOperands(), [&](OpOperand *input) {
      return producers.contains(input->get().getDefiningOp()) &&
             tailShaped.contains(input->get()) &&
             op.getMatchingIndexingMap(input).isIdentity();
    });
  };
  DominanceInfo dominance;
  auto isAfterTail = [&](Operation *user) {
    return dominance.properlyDominates(tail, user, false);
  };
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

bool fitsDispatchOperandLimit(GenericOp root, Operation *tail,
                              Operation *sibling) {
  llvm::SetVector<Operation *> group;
  for (Operation *op = root; op != tail; op = *op->user_begin()) {
    group.insert(op);
  }
  group.insert(tail);
  group.insert(sibling);

  llvm::DenseSet<Value> inputs;
  size_t results = 0;
  for (Operation *op : group) {
    for (Value operand : op->getOperands()) {
      Operation *producer = operand.getDefiningOp();
      if (isa<RankedTensorType>(operand.getType()) &&
          !isa_and_nonnull<linalg::FillOp, tensor::EmptyOp>(producer) &&
          !group.contains(producer)) {
        inputs.insert(operand);
      }
    }
    results += llvm::count_if(op->getResults(), [&](Value result) {
      return llvm::any_of(result.getUsers(), [&](Operation *user) {
        return !group.contains(user);
      });
    });
  }
  return inputs.size() + results <= kMaxDispatchOperands;
}

GenericOp mergeIntoTail(IRRewriter &rewriter, GenericOp tail,
                        GenericOp sibling) {
  SmallVector<Value> inputs;
  SmallVector<Value> inits;
  SmallVector<AffineMap> inputMaps;
  SmallVector<AffineMap> initMaps;
  SmallVector<Type> resultTypes;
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
  auto merged = GenericOp::create(
      rewriter, rewriter.getFusedLoc({tail.getLoc(), sibling.getLoc()}),
      resultTypes, inputs, inits, maps, tail.getIteratorTypesArray(),
      buildBody);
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
    : PassWrapper<FuseSiblingEpilogue, OperationPass<ModuleOp>> {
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
      }
    }
  }
};
} // namespace

std::unique_ptr<mlir::Pass> kashi::createFuseSiblingEpiloguePass() {
  return std::make_unique<FuseSiblingEpilogue>();
}
