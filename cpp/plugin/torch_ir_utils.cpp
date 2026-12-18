#include "torch_ir_utils.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/SetVector.h"

namespace kashi::torch_ir {
using namespace mlir;

Value roundBf16(OpBuilder &b, Location loc, Value value) {
  // BF16 keeps the upper 16 bits of the FP32 representation. Simply emitting
  // truncf followed by extf is insufficient: IREE's scalar promotion can make
  // both types FP32 and erase the rounding, changing later products and sums.
  // Add 0x7fff plus the last retained bit, then clear the low 16 bits. The
  // extra bit makes exact halfway cases round to an even retained value (RNE:
  // round to nearest, ties to even). Select NaNs unchanged so the integer bias
  // cannot turn a NaN into infinity. This is portable arithmetic, not a GPU
  // instruction choice, and creates no intermediate BF16 tensor in memory.
  auto i32 = b.getI32Type();
  Value bits = arith::BitcastOp::create(b, loc, i32, value);
  auto constant = [&](int32_t n) {
    return arith::ConstantIntOp::create(b, loc, i32, n);
  };
  Value upper = arith::ShRUIOp::create(b, loc, bits, constant(16));
  Value odd = arith::AndIOp::create(b, loc, upper, constant(1));
  Value bias = arith::AddIOp::create(b, loc, odd, constant(0x7fff));
  Value biased = arith::AddIOp::create(b, loc, bits, bias);
  Value rounded = arith::AndIOp::create(b, loc, biased, constant(-65536));
  Value back = arith::BitcastOp::create(b, loc, value.getType(), rounded);
  Value nan =
      arith::CmpFOp::create(b, loc, arith::CmpFPredicate::UNO, value, value);
  return arith::SelectOp::create(b, loc, nan, value, back);
}

Gather matchGather(Value value) {
  auto op = value.getDefiningOp<linalg::GenericOp>();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!op || !type || type.getRank() < 2 || op.getNumDpsInputs() != 1 ||
      op.getNumDpsInits() != 1 || op.getNumReductionLoops() ||
      op.getNumParallelLoops() != type.getRank()) {
    return {};
  }
  unsigned rank = type.getRank();
  auto maps = op.getIndexingMapsArray();
  if (maps[0] != AffineMap::get(rank, 0,
                                getAffineDimExpr(rank - 1, op.getContext())) ||
      !maps[1].isIdentity()) {
    return {};
  }
  Block &body = op.getRegion().front();
  auto yield = cast<linalg::YieldOp>(body.getTerminator());
  auto extract = yield.getOperand(0).getDefiningOp<tensor::ExtractOp>();
  if (!extract || extract->getBlock() != &body ||
      extract.getIndices().size() != rank ||
      extract.getTensor().getParentBlock() != op->getBlock()) {
    return {};
  }
  auto column = extract.getIndices().back().getDefiningOp<arith::IndexCastOp>();
  if (!column || column.getIn() != body.getArgument(0) ||
      !body.getArgument(0).getType().isInteger(64)) {
    return {};
  }
  auto source = cast<RankedTensorType>(extract.getTensor().getType());
  for (auto [axis, index] : llvm::enumerate(extract.getIndices().drop_back())) {
    if (auto loop = index.getDefiningOp<linalg::IndexOp>();
        loop && loop->getBlock() == &body && loop.getDim() == axis) {
      continue;
    }
    if (source.getDimSize(axis) != 1 || type.getDimSize(axis) != 1 ||
        !matchPattern(index, m_Zero())) {
      return {};
    }
  }
  return {extract.getTensor(), op.getInputs()[0]};
}

void eraseDeadChain(Operation *root) {
  llvm::SmallSetVector<Operation *, 16> work;
  work.insert(root);
  while (!work.empty()) {
    Operation *op = work.pop_back_val();
    if (!isOpTriviallyDead(op)) {
      continue;
    }
    auto enqueue = [&](Value value) {
      if (Operation *def = value.getDefiningOp();
          def && def->getBlock() == op->getBlock()) {
        work.insert(def);
      }
    };
    llvm::for_each(op->getOperands(), enqueue);
    llvm::SetVector<Value> captured;
    getUsedValuesDefinedAbove(op->getRegions(), captured);
    llvm::for_each(captured, enqueue);
    op->erase();
  }
}

} // namespace kashi::torch_ir
