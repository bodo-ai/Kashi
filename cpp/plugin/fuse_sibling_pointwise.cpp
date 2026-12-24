#include "fuse_sibling_pointwise.h"

#include <array>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/SetVector.h"

namespace {
using namespace mlir;

/// Siblings must fully overwrite tensor destinations without effects or
/// trapping scalar instructions: the second body's work may execute earlier.
bool isPointwise(linalg::GenericOp op) {
  if (!op || !op.hasPureTensorSemantics() || !op.getNumDpsInits() ||
      op.getNumReductionLoops() || !op.getNumParallelLoops() ||
      op->hasAttr("library_call") ||
      !op->getDiscardableAttrDictionary().empty()) {
    return false;
  }
  auto maps = op.getIndexingMapsArray();
  if (!llvm::all_of(
          maps, [](AffineMap map) { return map.isProjectedPermutation(); }) ||
      !llvm::all_of(ArrayRef<AffineMap>(maps).drop_front(op.getNumDpsInputs()),
                    [](AffineMap map) { return map.isIdentity(); })) {
    return false;
  }
  Block &body = op.getRegion().front();
  return llvm::all_of(
             body.getArguments().drop_front(op.getNumDpsInputs()),
             [](BlockArgument argument) { return argument.use_empty(); }) &&
         llvm::all_of(body.without_terminator(),
                      [](Operation &scalar) { return isPure(&scalar); });
}

/// Equal dynamic tensor types are not a size proof. Require either the same
/// destination, static extents, or empty tensors built from the same SSA sizes.
bool sameDomain(Value a, Value b) {
  auto at = cast<RankedTensorType>(a.getType());
  auto bt = cast<RankedTensorType>(b.getType());
  if (at.getShape() != bt.getShape() || at.getEncoding() || bt.getEncoding()) {
    return false;
  }
  if (a == b || at.hasStaticShape()) {
    return true;
  }
  auto ae = a.getDefiningOp<tensor::EmptyOp>();
  auto be = b.getDefiningOp<tensor::EmptyOp>();
  return ae && be && llvm::equal(ae.getDynamicSizes(), be.getDynamicSizes());
}

/// Merging the last two consumers gives IREE a chance to inline the producer.
/// Sharing a model input or a tensor still needed elsewhere is not enough.
bool sharePrivateIntermediate(linalg::GenericOp a, linalg::GenericOp b) {
  auto am = a.getIndexingMapsArray();
  auto bm = b.getIndexingMapsArray();
  for (auto [i, input] : llvm::enumerate(a.getInputs())) {
    for (auto [j, other] : llvm::enumerate(b.getInputs())) {
      if (input != other || am[i] != bm[j]) {
        continue;
      }
      auto producer = input.getDefiningOp<linalg::GenericOp>();
      if (isPointwise(producer) &&
          llvm::all_of(input.getUsers(), [&](Operation *user) {
            return user == a || user == b;
          })) {
        return true;
      }
    }
  }
  return false;
}

/// Leave each sibling available for fusion into its own reduction or matmul.
/// A reduction consuming both siblings does not compete with their fusion.
bool feedsSeparateReduction(Value result, Value sibling) {
  return llvm::any_of(result.getUsers(), [&](Operation *user) {
    auto op = dyn_cast<linalg::LinalgOp>(user);
    return op && op.getNumReductionLoops() &&
           !llvm::is_contained(user->getOperands(), sibling);
  });
}

/// Build one multi-output operation for a pair whose domain and dominance
/// were proved by the matcher. Deduplicate bindings by both tensor and map:
/// the same tensor indexed differently needs distinct scalar arguments.
linalg::GenericOp buildFused(linalg::GenericOp first, linalg::GenericOp second,
                             PatternRewriter &rewriter) {
  SmallVector<Value> inputs;
  SmallVector<AffineMap> maps;
  SmallVector<SmallVector<unsigned>> inputSlots;
  SmallVector<Value> outputs;
  SmallVector<Type> types;
  std::array<linalg::GenericOp, 2> siblings{first, second};
  for (auto op : siblings) {
    SmallVector<unsigned> slots;
    auto originalMaps = op.getIndexingMapsArray();
    for (auto [i, input] : llvm::enumerate(op.getInputs())) {
      unsigned slot = 0;
      while (slot < inputs.size() &&
             (inputs[slot] != input || maps[slot] != originalMaps[i])) {
        ++slot;
      }
      if (slot == inputs.size()) {
        inputs.push_back(input);
        maps.push_back(originalMaps[i]);
      }
      slots.push_back(slot);
    }
    inputSlots.push_back(std::move(slots));
    llvm::append_range(outputs, op.getOutputs());
    llvm::append_range(types, op->getResultTypes());
  }
  auto identity = AffineMap::getMultiDimIdentityMap(first.getNumParallelLoops(),
                                                    rewriter.getContext());
  maps.append(outputs.size(), identity);
  rewriter.setInsertionPoint(first);
  return linalg::GenericOp::create(
      rewriter, first.getLoc(), types, inputs, outputs, maps,
      first.getIteratorTypesArray(),
      [&](OpBuilder &builder, Location loc, ValueRange arguments) {
        SmallVector<Value> yields;
        for (auto [i, original] : llvm::enumerate(siblings)) {
          IRMapping mapping;
          Block &body = original.getRegion().front();
          for (auto [j, argument] :
               llvm::enumerate(body.getArguments().take_front(
                   original.getNumDpsInputs()))) {
            mapping.map(argument, arguments[inputSlots[i][j]]);
          }
          for (Operation &scalar : body.without_terminator()) {
            builder.clone(scalar, mapping);
          }
          auto yield = cast<linalg::YieldOp>(body.getTerminator());
          for (Value result : yield.getValues()) {
            yields.push_back(mapping.lookupOrDefault(result));
          }
        }
        linalg::YieldOp::create(builder, loc, yields);
      });
}

struct FuseSiblings final : OpRewritePattern<linalg::GenericOp> {
  DominanceInfo &dominance;
  std::uint64_t *applications;

  /// Reuse block dominance across rewrites; this pass never changes the CFG.
  FuseSiblings(MLIRContext *context, DominanceInfo &dominance,
               std::uint64_t *applications)
      : OpRewritePattern(context), dominance(dominance),
        applications(applications) {}

  // Before (abridged Linalg IR; T = tokens, F = factors):
  //   %positions = linalg.generic ... -> tensor<?xFxi64>
  //   %cos = linalg.generic ins(%positions, %cos_columns) ... {
  //     ... normalize negative row/column indices ...
  //     %c = tensor.extract %cache[%row, %column]
  //     linalg.yield %c
  //   } -> tensor<?xFxbf16>
  //   %sin_columns = linalg.generic ... { linalg.index; addi ... }
  //   %sin = linalg.generic ins(%positions, %sin_columns) ... {
  //     ... normalize negative row/column indices ...
  //     %s = tensor.extract %cache[%row, %column]
  //     linalg.yield %s
  //   } -> tensor<?xFxbf16>
  //
  // After (coordinate-only producers have first been scalar-inlined):
  //   %cos, %sin = linalg.generic ins(%positions) outs(%empty, %empty) {
  //     ... original cosine indexing and cache extraction ...
  //     ... original sine indexing and cache extraction ...
  //     linalg.yield %c, %s
  //   } -> (tensor<?xFxbf16>, tensor<?xFxbf16>)
  //
  // IREE can now fuse the shared position selection into this one consumer.
  // Ordinary producer/consumer fusion instead selects one sibling and can
  // leave the shared positions as an exported intermediate for the other.
  // The transformation is independent of RoPE: it combines pure pointwise
  // regions with equal proven loop extents and a common indexed tensor input.
  // Scalar operations, signed index corrections, rounding flags, output order,
  // and existing output barriers are preserved; no factor formula is rebuilt.
  // Insert before the earlier sibling so its intervening users remain valid.
  // If any later input/capture does not dominate that point, leave the pair.
  /// Merge compatible siblings without invalidating either result's users.
  LogicalResult matchAndRewrite(linalg::GenericOp second,
                                PatternRewriter &rewriter) const override {
    // Never grow an already fused pair on a later greedy iteration.
    if (second->getNumResults() != 1 || !isPointwise(second) ||
        !dominance.hasSSADominance(second->getBlock())) {
      return failure();
    }
    for (Operation *previous = second->getPrevNode(); previous;
         previous = previous->getPrevNode()) {
      auto first = dyn_cast<linalg::GenericOp>(previous);
      if (!first || first->getNumResults() != 1 || !isPointwise(first) ||
          !sharePrivateIntermediate(first, second)) {
        continue;
      }
      Value a = first->getResult(0), b = second->getResult(0);
      if (feedsSeparateReduction(a, b) && feedsSeparateReduction(b, a)) {
        continue;
      }
      if (!sameDomain(first.getOutputs().front(),
                      second.getOutputs().front())) {
        continue;
      }
      llvm::SetVector<Value> captures;
      getUsedValuesDefinedAbove(second.getRegion(), captures);
      auto available = [&](Value value) {
        // A result of first is not available immediately before first.
        return dominance.properlyDominates(value, first);
      };
      if (!llvm::all_of(second->getOperands(), available) ||
          !llvm::all_of(captures, available)) {
        continue;
      }

      auto fused = buildFused(first, second, rewriter);
      rewriter.replaceOp(first, fused->getResult(0));
      rewriter.replaceOp(second, fused->getResult(1));
      if (applications) {
        ++*applications;
      }
      return success();
    }
    return failure();
  }
};

struct FuseSiblingPointwise final
    : PassWrapper<FuseSiblingPointwise, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseSiblingPointwise)

  /// Share the optional counter with the compiler's optimization report.
  explicit FuseSiblingPointwise(std::uint64_t *applications)
      : applications(applications) {}

  std::uint64_t *applications;

  /// Identify the post-GlobalOptimization checkpoint transformation.
  StringRef getArgument() const override {
    return "kashi-fuse-sibling-pointwise";
  }
  /// Explain the reusable work exposed to IREE's producer/consumer fusion.
  StringRef getDescription() const override {
    return "Fuse compatible read-only pointwise siblings with shared inputs";
  }
  /// Register the dialects used when cloning coordinate generators.
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    tensor::TensorDialect>();
  }
  /// Inline cheap coordinate recipes, then combine sibling outputs before
  /// IREE chooses separate dispatch roots. Neither step changes the CFG.
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    linalg::populateElementwiseOpsFusionPatterns(
        patterns, [](OpOperand *operand) {
          auto producer = operand->get().getDefiningOp<linalg::GenericOp>();
          auto consumer = dyn_cast<linalg::GenericOp>(operand->getOwner());
          if (!isPointwise(producer) || !isPointwise(consumer) ||
              producer.getNumDpsInputs()) {
            return false;
          }
          // Do not duplicate tensor reads or arbitrary captured computations.
          // Coordinate arithmetic needs only indices and literal constants.
          if (!llvm::all_of(
                  producer.getRegion().front().without_terminator(),
                  [](Operation &scalar) {
                    return (isa<linalg::IndexOp>(scalar) ||
                            isa<arith::ArithDialect>(scalar.getDialect())) &&
                           llvm::none_of(
                               scalar.getResultTypes(),
                               [](Type type) { return isa<ShapedType>(type); });
                  })) {
            return false;
          }
          llvm::SetVector<Value> captures;
          getUsedValuesDefinedAbove(producer.getRegion(), captures);
          return llvm::all_of(captures, [](Value value) {
            return !isa<ShapedType>(value.getType()) &&
                   value.getDefiningOp<arith::ConstantOp>() != nullptr;
          });
        });
    DominanceInfo dominance(getOperation());
    patterns.add<FuseSiblings>(&getContext(), dominance, applications);
    GreedyRewriteConfig config;
    config.setUseTopDownTraversal(true);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      signalPassFailure();
    }
  }
};
} // namespace

std::unique_ptr<mlir::Pass>
kashi::createFuseSiblingPointwisePass(std::uint64_t *applications) {
  return std::make_unique<FuseSiblingPointwise>(applications);
}
