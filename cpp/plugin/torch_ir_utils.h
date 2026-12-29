// Shared matching, scalar construction, and cleanup helpers for compiler
// passes. Alias and escape proofs also track observable tensor storage and
// metadata; see [partitioning](../../specs/partitioning.md) for the surrounding
// policy.

#pragma once

#include <cstdint>
#include <optional>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

namespace kashi::torch_ir {

/// Reject arithmetic properties that would be lost when rebuilding scalars.
/// Fast-math flags permit changed floating-point behavior, and an explicit
/// rounding mode may differ from the default used by the replacement.
inline bool hasDefaultFloatSemantics(mlir::Operation *op) {
  using namespace mlir;
  if (auto fast = dyn_cast<arith::ArithFastMathInterface>(op)) {
    auto flags = fast.getFastMathFlagsAttr();
    if (flags && flags.getValue() != arith::FastMathFlags::none) {
      return false;
    }
  }
  auto rounding = dyn_cast<arith::ArithRoundingModeInterface>(op);
  return !rounding || !rounding.getRoundingModeAttr();
}

/// Match a tensor produced by a single scalar ScalarOp in linalg.generic.
/// Require one result/destination, the given input/output indexing maps, only
/// parallel loops, and the scalar result as the yielded value. Floating-point
/// flags and rounding must be default. Return the scalar op or an empty op.
/// Operand wiring is unchecked: the scalar may read captures or the
/// destination; use elementwise when operands must be the input block arguments
/// in order.
template <typename ScalarOp>
ScalarOp pointwise(mlir::Value value, llvm::ArrayRef<mlir::AffineMap> maps) {
  using namespace mlir;
  auto op = value.getDefiningOp<linalg::GenericOp>();
  if (!op || op.getNumDpsInits() != 1 || op->getNumResults() != 1 ||
      op.getIndexingMapsArray() != maps || op.getNumReductionLoops() != 0 ||
      op.getNumParallelLoops() != maps.front().getNumDims()) {
    return {};
  }
  Block &body = op.getRegion().front();
  if (!llvm::hasSingleElement(body.without_terminator())) {
    return {};
  }
  auto scalar = dyn_cast<ScalarOp>(body.front());
  auto yield = cast<linalg::YieldOp>(body.getTerminator());
  return scalar && yield.getOperand(0) == scalar->getResult(0) &&
                 hasDefaultFloatSemantics(scalar)
             ? scalar
             : ScalarOp{};
}

/// Return the inputs of the linalg.generic directly containing scalar.
inline mlir::ValueRange inputs(mlir::Operation *scalar) {
  return llvm::cast<mlir::linalg::GenericOp>(scalar->getParentOp()).getInputs();
}

/// Match pointwise and require scalar operands to be input arguments in order.
/// Unlike pointwise alone, this rejects captures and destination-argument
/// reads.
template <typename ScalarOp>
ScalarOp elementwise(mlir::Value value, llvm::ArrayRef<mlir::AffineMap> maps) {
  auto scalar = pointwise<ScalarOp>(value, maps);
  if (!scalar || scalar->getNumOperands() != inputs(scalar).size() ||
      !llvm::equal(scalar->getOperands(),
                   scalar->getBlock()->getArguments().drop_back())) {
    return {};
  }
  return scalar;
}

/// Test whether value is scalar's first block argument, not a capture.
/// The containing linalg.generic must have at least one input operand.
inline bool firstInput(mlir::Operation *scalar, mlir::Value value) {
  return value == scalar->getBlock()->getArgument(0);
}

/// Read an FP literal without evaluating arbitrary producers.
inline std::optional<llvm::APFloat> floatConstant(mlir::Value value) {
  mlir::FloatAttr attr;
  if (mlir::matchPattern(value, mlir::m_Constant(&attr))) {
    return attr.getValue();
  }
  return std::nullopt;
}

/// Return an FP32 scalar, extending a narrower floating-point value if needed.
/// The input must be FP32 or a narrower floating-point scalar, not a tensor.
inline mlir::Value asF32(mlir::OpBuilder &b, mlir::Location loc,
                         mlir::Value value) {
  if (value.getType().isF32()) {
    return value;
  }
  return mlir::arith::ExtFOp::create(b, loc, b.getF32Type(), value,
                                     mlir::arith::FastMathFlagsAttr{});
}

/// Round an FP32 scalar to BF16 precision, returning FP32 with NaNs unchanged.
/// Use round-to-nearest, ties-to-even arithmetic that survives scalar promotion
/// without materializing an intermediate BF16 tensor.
mlir::Value roundBf16(mlir::OpBuilder &b, mlir::Location loc,
                      mlir::Value value);

/// Source and rank-one index tensor of a last-axis gather; both empty on
/// failure.
struct Gather {
  mlir::Value source;
  mlir::Value indices;
};

/// Match a lowered last-axis gather: out[..., c] = source[..., indices[c]].
/// Require an all-parallel linalg.generic of rank at least one that reads a
/// rank-one i64 index tensor and yields a tensor.extract from a captured source
/// in the same enclosing block. Leading coordinates keep their loop indices,
/// or use zero for axes proven size one in both source and output, as in
/// [T,1,F]. Return the original source and indices, or an empty Gather on
/// mismatch, so rewrites can relocate the lookup without assuming the index
/// tensor's values.
Gather matchGather(mlir::Value value);

/// Erase unused producers without deleting values still needed by other users.
/// Follow both explicit operands and values captured from enclosing regions:
/// tensor.extract can keep an old tensor alive without listing it as an input.
/// Restrict cleanup to the same block as root; live or effectful operations
/// stay.
void eraseDeadChain(mlir::Operation *root);

/// Read a constant Torch integer without evaluating arbitrary IR.
inline std::optional<int64_t> constantInt(mlir::Value value) {
  if (auto constant =
          value.getDefiningOp<mlir::torch::Torch::ConstantIntOp>()) {
    return constant.getValueAttr().getInt();
  }
  return std::nullopt;
}

/// Scalar constants dominate every clone; tensor literals are not scalar
/// leaves.
inline bool isScalarConstant(mlir::Operation *op) {
  namespace Torch = mlir::torch::Torch;
  return op && mlir::isa<Torch::ConstantIntOp, Torch::ConstantFloatOp,
                         Torch::ConstantBoolOp, Torch::ConstantNoneOp,
                         Torch::ConstantDeviceOp>(op);
}

/// Normalize a constant axis and reject indices outside the rank.
inline std::optional<int64_t> normalizeAxis(mlir::Value value, int64_t rank) {
  auto dim = constantInt(value);
  if (!dim || *dim < -rank || *dim >= rank) {
    return std::nullopt;
  }
  return *dim < 0 ? *dim + rank : *dim;
}

/// Check whether the size query names the same tensor and axis.
inline bool isSizeOf(mlir::torch::Torch::AtenSizeIntOp size, mlir::Value input,
                     int64_t dim, int64_t rank) {
  return size && size.getSelf() == input &&
         normalizeAxis(size.getDim(), rank) == dim;
}

/// Compute a static element count without overflowing.
inline std::optional<int64_t>
staticElementCount(llvm::ArrayRef<int64_t> sizes) {
  int64_t count = 1;
  for (int64_t size : sizes) {
    if (size == mlir::torch::Torch::kUnknownSize ||
        llvm::MulOverflow(count, size, count)) {
      return std::nullopt;
    }
  }
  return count;
}

/// Identify tensors and containers that can carry aliases.
inline bool mayCarryAlias(mlir::Type type) {
  using namespace mlir::torch::Torch;
  return llvm::isa<BaseTensorType, AnyType, DictType, ListType, OptionalType,
                   TupleType, UnionType>(type);
}

/// Recognize Torch reshape and view operations.
inline bool isResize(mlir::Operation *op) {
  using namespace mlir::torch::Torch;
  return op && llvm::isa<AtenReshapeOp, AtenViewOp>(op);
}

/// Return the sole function block if none of its operations has a nested body;
/// otherwise return nullptr. The shared alias and escape scans assume this
/// straight-line ordering. They do not merge information across branch joins,
/// inspect loop bodies, or analyze arbitrary control flow, so callers must skip
/// functions outside this supported structure rather than overlook hidden uses.
inline mlir::Block *getStraightLineBody(mlir::func::FuncOp function) {
  if (!function.getBody().hasOneBlock()) {
    return nullptr;
  }
  auto &body = function.front();
  if (llvm::any_of(body.without_terminator(), [](mlir::Operation &op) {
        return op.getNumRegions() != 0;
      })) {
    return nullptr;
  }
  return &body;
}

/// Recognize producers of standard row-major strides.
inline bool hasCanonicalLayout(mlir::Value input) {
  using namespace mlir::torch::Torch;
  if (input.getDefiningOp<ValueTensorLiteralOp>()) {
    return true;
  }
  // clone(contiguous_format) allocates canonical strides. In contrast,
  // contiguous() may return its input with arbitrary singleton strides.
  constexpr int64_t contiguousFormat = 0;
  auto clone = input.getDefiningOp<AtenCloneOp>();
  return clone && llvm::isa<ValueTensorType>(clone.getSelf().getType()) &&
         constantInt(clone.getMemoryFormat()) == contiguousFormat;
}

/// Read schema-proven writes for an opaque call with fresh tensor/scalar
/// results. Fresh results do not alias inputs, even when the call writes an
/// output buffer. Containers and unknown/alias-returning calls keep the
/// conservative analysis. Return a null attribute when the schema proof is
/// missing or unsupported.
inline mlir::DenseI64ArrayAttr getSchemaMutableOperands(mlir::Operation *op) {
  using namespace mlir;
  using namespace mlir::torch::Torch;
  if (!op || !isa<OperatorOp>(op) ||
      !op->getAttrOfType<UnitAttr>("kashi.schema_fresh_results")) {
    return {};
  }
  auto writes =
      op->getAttrOfType<DenseI64ArrayAttr>("kashi.schema_mutable_operands");
  if (!writes ||
      llvm::any_of(writes.asArrayRef(),
                   [&](int64_t index) {
                     return index < 0 || static_cast<uint64_t>(index) >=
                                             op->getNumOperands();
                   }) ||
      llvm::any_of(op->getResultTypes(), [](Type type) {
        return !isa<BaseTensorType>(type) && mayCarryAlias(type);
      })) {
    return {};
  }
  return writes;
}

/// Return a conservative set of values whose aliases can reach a mutation or
/// an object-identity test.
///
/// Seed the search at possible observers, then follow operand/result
/// connections in both directions through operations without HasValueSemantics.
/// That trait permits reasoning from values rather than tensor identity or
/// shared storage; such operations stop this search. Schema-proven fresh opaque
/// results also stop alias propagation, while their written operands still seed
/// observation. Other unfamiliar operations conservatively connect all
/// alias-capable inputs and outputs, which can retain safe-to-remove views.
/// This is not a precise storage-alias analysis, and it only supports the
/// single, unnested block accepted by
/// getStraightLineBody. Returns are handled separately by findEscapes because
/// callers can observe returned metadata.
inline llvm::DenseSet<mlir::Value> findObservedAliases(mlir::Block &body) {
  using namespace mlir;
  using namespace mlir::torch::Torch;
  namespace TorchTraits = mlir::torch::Torch::OpTrait;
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
        isa<func::ReturnOp>(op) || !visited.insert(op).second ||
        getSchemaMutableOperands(op)) {
      return;
    }
    // A read-only view still connects its result to the source tensor's
    // storage. Its shape list contains integers describing dimensions, not
    // aliases of that storage; neither using a list for a view nor sharing the
    // list with another view connects their tensors. Callers separately reject
    // mutated shape lists. For other operations without value semantics,
    // connect all alias-capable operands and results rather than assume they
    // are independent.
    if (isResize(op) || isa<AtenSliceTensorOp>(op)) {
      mark(op->getOperand(0));
    } else {
      llvm::for_each(op->getOperands(), mark);
    }
    llvm::for_each(op->getResults(), mark);
  };

  for (Operation &op : body.without_terminator()) {
    if (auto writes = getSchemaMutableOperands(&op)) {
      // Read-only operands cannot observe a mutation to a fresh output buffer.
      for (int64_t index : writes.asArrayRef()) {
        mark(op.getOperand(index));
      }
      continue;
    }
    // The Python-graph importer can use vtensor (value-tensor) types even at
    // runtime calls that mutate tensors. The type alone is therefore not a
    // no-mutation guarantee: use operation traits and memory effects, and also
    // include identity tests even though they do not write element storage.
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
      // Separate parameters need not have disjoint storage: a Python caller can
      // pass (x, x) or (x, x.view(...)). Once one argument reaches an observer,
      // include every alias-capable argument: storage independence is not
      // given.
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

/// Return values that may carry an alias or metadata dependency to a function
/// result. A returned view can share all elements with its input yet remain a
/// distinct tensor object with independent sizes, strides (storage steps per
/// index), and storage offset (where its first element starts in the
/// allocation). Forwarding the input could change identity tests or the effect
/// of later metadata mutations performed by the Python caller.
///
/// Scan the accepted straight-line block backwards, following every operand of
/// an operation whose result escapes unless it has HasValueSemantics. This is
/// deliberately broader than exact storage aliasing: containers and shape-list
/// dependencies may be included too. It is not a control-flow or nested-region
/// analysis; callers must first use getStraightLineBody.
inline llvm::DenseSet<mlir::Value> findEscapes(mlir::Block &body) {
  using namespace mlir;
  // Start with every returned value, even if it has no in-function observers.
  // External callers are outside the mutation/identity scan above.
  llvm::DenseSet<Value> escaped;
  auto outputs = body.getTerminator()->getOperands();
  escaped.insert(outputs.begin(), outputs.end());
  for (Operation &op : llvm::reverse(body.without_terminator())) {
    if (!op.hasTrait<torch::Torch::OpTrait::HasValueSemantics>() &&
        llvm::any_of(op.getResults(),
                     [&](Value v) { return escaped.contains(v); })) {
      auto operands = op.getOperands();
      escaped.insert(operands.begin(), operands.end());
    }
  }
  return escaped;
}

} // namespace kashi::torch_ir
