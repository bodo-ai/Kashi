#include "fuse_whole_head_rope.h"

#include <optional>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/SetVector.h"

namespace {
using namespace mlir;
using Iterator = utils::IteratorType;

/// Reject arithmetic properties that would be lost when rebuilding scalars.
/// Fast-math flags permit changed floating-point behavior, and an explicit
/// rounding mode may differ from the default used by the replacement.
bool hasDefaultFloatSemantics(Operation *op) {
  if (auto fast = dyn_cast<arith::ArithFastMathInterface>(op)) {
    auto flags = fast.getFastMathFlagsAttr();
    if (flags && flags.getValue() != arith::FastMathFlags::none) {
      return false;
    }
  }
  auto rounding = dyn_cast<arith::ArithRoundingModeInterface>(op);
  return !rounding || !rounding.getRoundingModeAttr();
}

/// Match one scalar operation with exactly the specified operand indexing.
/// The result must be fully overwritten; its destination is only for shape.
template <typename ScalarOp>
ScalarOp pointwise(Value value, ArrayRef<AffineMap> maps) {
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

/// Return the tensor inputs corresponding to a matched scalar region.
ValueRange inputs(Operation *scalar) {
  return cast<linalg::GenericOp>(scalar->getParentOp()).getInputs();
}

/// Check scalar operand wiring as well as operation names and indexing maps.
template <typename ScalarOp>
ScalarOp elementwise(Value value, ArrayRef<AffineMap> maps) {
  auto scalar = pointwise<ScalarOp>(value, maps);
  if (!scalar || scalar->getNumOperands() != inputs(scalar).size() ||
      !llvm::equal(scalar->getOperands(),
                   scalar->getBlock()->getArguments().drop_back())) {
    return {};
  }
  return scalar;
}

/// Test that a scalar is a region's first input, not a capture or destination.
bool firstInput(Operation *scalar, Value value) {
  return value == scalar->getBlock()->getArgument(0);
}

/// Read an FP literal without evaluating arbitrary producers.
std::optional<APFloat> floatConstant(Value value) {
  FloatAttr attr;
  if (matchPattern(value, m_Constant(&attr))) {
    return attr.getValue();
  }
  return std::nullopt;
}

/// Each output channel (numeric component) selects the source's last axis
/// using its entry in a rank-one index tensor. Other axes retain their indices.
struct Gather {
  Value source;
  Value indices;
};

/// Recognize index_select after Torch lowering, including coefficient tables
/// with shape [tokens, 1, factors]. The size-one axis shares factors across
/// heads. Preserve the index tensor instead of assuming its runtime values.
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

/// A matched root-mean-square normalization for [tokens, heads, channels].
/// A token is one input item; each head is an independently normalized vector,
/// and a channel is one numeric component of that vector. FP32 arithmetic
/// multiplies raw by rsqrt(mean(raw * raw) + epsilon), then by a learned gain.
/// rsqrt denotes the reciprocal square root. epsilon is the stabilizing scalar
/// added before that square root; the rewrite preserves its original value.
/// addOne means the gain is (weight + 1); roundBeforeWeight records whether
/// the source rounds to bfloat16 (BF16) before that multiplication, not after.
struct Normalization {
  Value raw;
  Value weight;
  APFloat epsilon;
  bool addOne;
  bool roundBeforeWeight;
};

/// Index the [token, head, channel] tensor and its broadcast operands.
struct HeadMaps {
  AffineMap full;
  AffineMap channel;
  AffineMap row;
};

/// Verify that the row sum squares the same head used by channel normalization.
bool isSumOfSquares(linalg::GenericOp sum, Value wide, const HeadMaps &maps) {
  if (!sum || sum.getNumDpsInputs() != 1 || sum.getNumDpsInits() != 1 ||
      sum.getIndexingMapsArray() != ArrayRef<AffineMap>{maps.full, maps.row} ||
      sum.getIteratorTypesArray() != ArrayRef<Iterator>{Iterator::parallel,
                                                        Iterator::parallel,
                                                        Iterator::reduction}) {
    return false;
  }
  auto fill = sum.getOutputs()[0].getDefiningOp<linalg::FillOp>();
  Block &body = sum.getRegion().front();
  auto yield = cast<linalg::YieldOp>(body.getTerminator());
  auto add = dyn_cast<arith::AddFOp>(body.front());
  if (!fill || !matchPattern(fill.getInputs()[0], m_PosZeroFloat()) || !add ||
      !llvm::hasSingleElement(body.without_terminator()) ||
      yield.getOperand(0) != add.getResult() ||
      !hasDefaultFloatSemantics(add) ||
      !llvm::equal(add->getOperands(), body.getArguments())) {
    return false;
  }
  Value squared = sum.getInputs()[0];
  if (auto power = pointwise<math::FPowIOp>(squared, {maps.full, maps.full})) {
    APInt exponent;
    return firstInput(power, power.getLhs()) &&
           matchPattern(power.getRhs(), m_ConstantInt(&exponent)) &&
           exponent == 2 && inputs(power)[0] == wide;
  }
  auto square =
      elementwise<arith::MulFOp>(squared, {maps.full, maps.full, maps.full});
  return square && inputs(square)[0] == wide && inputs(square)[1] == wide;
}

/// Recognize FP32-to-BF16 rounding before or after gain multiplication.
arith::TruncFOp matchNormCast(Value value, AffineMap full) {
  auto trunc = elementwise<arith::TruncFOp>(value, {full, full});
  return trunc && trunc.getIn().getType().isF32() && trunc.getType().isBF16()
             ? trunc
             : arith::TruncFOp{};
}

/// Recover normalization operands and its original BF16 rounding placement.
/// The sum, reciprocal square root, and scaling must use the same head and
/// default floating-point semantics; combining unrelated reductions would
/// silently normalize with another vector's statistics. Return no match if
/// the recipe differs. raw may be BF16 or already FP32 after a driver copy.
std::optional<Normalization> matchNormalization(Value head,
                                                const HeadMaps &maps) {
  auto *context = head.getContext();
  auto full = maps.full;
  auto afterWeight = matchNormCast(head, full);
  auto weighted = elementwise<arith::MulFOp>(
      afterWeight ? inputs(afterWeight)[0] : head, {full, maps.channel, full});
  if (!weighted) {
    return {};
  }
  Value scaledValue = inputs(weighted)[0];
  if (!afterWeight) {
    auto beforeWeight = matchNormCast(scaledValue, full);
    if (!beforeWeight) {
      return {};
    }
    scaledValue = inputs(beforeWeight)[0];
  }
  auto scaled = elementwise<arith::MulFOp>(scaledValue, {full, maps.row, full});
  if (!scaled) {
    return {};
  }
  Value wide = inputs(scaled)[0];
  auto rows = AffineMap::getMultiDimIdentityMap(2, context);
  auto inv = elementwise<math::RsqrtOp>(inputs(scaled)[1], {rows, rows});
  auto bias = inv ? pointwise<arith::AddFOp>(inputs(inv)[0], {rows, rows})
                  : arith::AddFOp{};
  if (!bias || !firstInput(bias, bias.getLhs())) {
    return {};
  }
  auto eps = floatConstant(bias.getRhs());
  auto mean = pointwise<arith::DivFOp>(inputs(bias)[0], {rows, rows});
  if (!eps || !mean || !firstInput(mean, mean.getLhs())) {
    return {};
  }
  auto width = floatConstant(mean.getRhs());
  auto headType = cast<RankedTensorType>(head.getType());
  if (!width || width->convertToDouble() !=
                    static_cast<double>(headType.getShape().back())) {
    return {};
  }
  auto sum = inputs(mean)[0].getDefiningOp<linalg::GenericOp>();
  if (!isSumOfSquares(sum, wide, maps)) {
    return {};
  }
  Value weight = inputs(weighted)[1];
  auto weights = AffineMap::getMultiDimIdentityMap(1, context);
  bool addOne = false;
  // Only fold a wide gain. A BF16 (weight + 1) has already rounded and
  // must be read as-is, not recomputed in FP32 inside the epilogue.
  if (auto gain = pointwise<arith::AddFOp>(weight, {weights, weights});
      gain && gain.getType().isF32() && firstInput(gain, gain.getLhs()) &&
      matchPattern(gain.getRhs(), m_OneFloat())) {
    weight = inputs(gain)[0];
    addOne = true;
  }
  if (auto ext = elementwise<arith::ExtFOp>(wide, {full, full});
      ext && ext.getIn().getType().isBF16()) {
    wide = inputs(ext)[0];
  }
  if (auto ext = elementwise<arith::ExtFOp>(weight, {weights, weights});
      ext && ext.getIn().getType().isBF16()) {
    weight = inputs(ext)[0];
  }
  return Normalization{wide, weight, *eps, addOne, !afterWeight};
}

/// Round an FP32 scalar to BF16 precision but return its value as FP32.
/// BF16 keeps the upper 16 bits of the FP32 representation. Simply emitting
/// truncf followed by extf is insufficient: IREE's scalar promotion can make
/// both types FP32 and erase the rounding, changing later products and sums.
/// Add 0x7fff plus the last retained bit, then clear the low 16 bits. The extra
/// bit makes exact halfway cases round to an even retained value (RNE:
/// round to nearest, ties to even). Select NaNs unchanged so the integer bias
/// cannot turn a NaN into infinity. This is portable arithmetic, not a GPU
/// instruction choice, and creates no intermediate BF16 tensor in memory.
Value roundBf16(OpBuilder &b, Location loc, Value value) {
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

/// Widen BF16 inputs without introducing a separately materialized tensor.
Value asF32(OpBuilder &b, Location loc, Value value) {
  if (value.getType().isF32()) {
    return value;
  }
  return arith::ExtFOp::create(b, loc, b.getF32Type(), value,
                               arith::FastMathFlagsAttr{});
}

/// Reduce [T,H,D] raw heads to one FP32 sum of squares per [T,H] vector.
/// T counts tokens, H independent heads, and D channels within each head.
/// The current channel and its rotary partner belong to the same vector, so
/// both reuse this sum instead of reducing twice or storing normalized heads.
Value buildRowSums(OpBuilder &b, Location loc, const Normalization &norm,
                   const HeadMaps &maps, ArrayRef<int64_t> shape) {
  auto f32 = b.getF32Type();
  auto rowType = RankedTensorType::get(shape.drop_back(), f32);
  SmallVector<Value, 2> dims;
  for (auto [axis, size] : llvm::enumerate(rowType.getShape())) {
    if (ShapedType::isDynamic(size)) {
      dims.push_back(
          tensor::DimOp::create(b, loc, norm.raw, static_cast<int64_t>(axis)));
    }
  }
  Value init = tensor::EmptyOp::create(b, loc, rowType.getShape(), f32, dims);
  Value zero = arith::ConstantFloatOp::create(b, loc, f32, APFloat(0.0F));
  Value filled =
      linalg::FillOp::create(b, loc, ValueRange{zero}, ValueRange{init})
          .getResult(0);
  return linalg::GenericOp::create(
             b, loc, TypeRange{rowType}, ValueRange{norm.raw},
             ValueRange{filled}, ArrayRef<AffineMap>{maps.full, maps.row},
             ArrayRef<Iterator>{Iterator::parallel, Iterator::parallel,
                                Iterator::reduction},
             [](OpBuilder &nb, Location at, ValueRange args) {
               Value x = asF32(nb, at, args[0]);
               Value square = arith::MulFOp::create(nb, at, x, x);
               Value sum = arith::AddFOp::create(nb, at, square, args[1]);
               linalg::YieldOp::create(nb, at, sum);
             })
      .getResult(0);
}

/// Reuse the source rotation's lookups rather than infer a pairing convention.
/// partner selects the other channel of a pair; cos and sin select its rotary
/// coefficients. first chooses the negative cross term. active is an optional
/// channel mask: when absent every channel rotates; otherwise false channels
/// retain their normalized value. A lane here is a channel, not a GPU thread.
struct Rotary {
  Gather partner;
  Gather cos;
  Gather sin;
  Value active;
  Value first;
};

/// Shared FP32 invariants captured by the epilogue for every channel.
struct NormConstants {
  Value width;
  Value epsilon;
  Value one;
};

/// Emit one channel's normalization and optional position-dependent rotation.
/// args supplies raw value, weight, shared row sum, sign selector, partner
/// index, factor index, and optionally the active-channel mask, in that order.
/// The inactive tail must still be normalized but must not read a partner or
/// factor: those indices need not be valid outside the original rotary part.
Value emitLane(OpBuilder &b, Location loc, const Normalization &norm,
               const Rotary &rope, ValueRange args,
               const NormConstants &constants) {
  Value mean = arith::DivFOp::create(b, loc, args[2], constants.width);
  Value variance = arith::AddFOp::create(b, loc, mean, constants.epsilon);
  Value inverse = math::RsqrtOp::create(b, loc, variance);
  auto normalize = [&](Value x, Value w) -> Value {
    Value weight = asF32(b, loc, w);
    if (constants.one) {
      weight = arith::AddFOp::create(b, loc, weight, constants.one);
    }
    Value scaled = arith::MulFOp::create(b, loc, asF32(b, loc, x), inverse);
    if (norm.roundBeforeWeight) {
      scaled = roundBf16(b, loc, scaled);
    }
    return arith::MulFOp::create(b, loc, scaled, weight);
  };
  Value direct = normalize(args[0], args[1]);
  Value token = linalg::IndexOp::create(b, loc, 0);
  Value head = linalg::IndexOp::create(b, loc, 1);
  auto bf16 = b.getBF16Type();
  auto rotate = [&]() {
    Value p = arith::IndexCastOp::create(b, loc, b.getIndexType(), args[4]);
    Value freq = arith::IndexCastOp::create(b, loc, b.getIndexType(), args[5]);
    Value px =
        tensor::ExtractOp::create(b, loc, norm.raw, ValueRange{token, head, p});
    Value pw = tensor::ExtractOp::create(b, loc, norm.weight, ValueRange{p});
    auto loadFactor = [&](Value source) {
      SmallVector<Value, 3> indices{token};
      // The compact per-token table may retain a broadcast head dimension.
      if (cast<RankedTensorType>(source.getType()).getRank() == 3) {
        indices.push_back(arith::ConstantIndexOp::create(b, loc, 0));
      }
      indices.push_back(freq);
      return asF32(b, loc, tensor::ExtractOp::create(b, loc, source, indices));
    };
    // Keep the BF16 boundaries even when IREE promotes the scalar math.
    Value product = arith::MulFOp::create(b, loc, roundBf16(b, loc, direct),
                                          loadFactor(rope.cos.source));
    Value cross =
        arith::MulFOp::create(b, loc, roundBf16(b, loc, normalize(px, pw)),
                              loadFactor(rope.sin.source));
    cross = roundBf16(b, loc, cross);
    Value neg = arith::NegFOp::create(b, loc, cross);
    Value signedCross = arith::SelectOp::create(b, loc, args[3], neg, cross);
    Value rotated =
        arith::AddFOp::create(b, loc, roundBf16(b, loc, product), signedCross);
    return arith::TruncFOp::create(b, loc, bf16, rotated).getResult();
  };
  if (!rope.active) {
    return rotate();
  }
  auto select = scf::IfOp::create(b, loc, TypeRange{bf16}, args[6], true);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(select.thenBlock());
  scf::YieldOp::create(b, loc, rotate());
  b.setInsertionPointToStart(select.elseBlock());
  scf::YieldOp::create(
      b, loc, arith::TruncFOp::create(b, loc, bf16, direct).getResult());
  return select.getResult(0);
}

/// Replace normalization followed by rotary reads with a whole-head epilogue.
//
// Root-mean-square normalization scales every channel of a head using that
// vector's mean square; a head is an independently processed vector for one
// token (input item). Rotary position encoding, or RoPE, then mixes pairs of
// channels using position-dependent cosine/sine coefficients. The epilogue is
// the per-channel computation after the sum-of-squares reduction.
//
// A linalg.generic describes a loop nest and a scalar body. Its indexing maps
// tell how loop indices select elements of each declared tensor input. Here
// tensor.extract instead reads the normalized tensor from outside that body,
// at a partner index supplied by another tensor. That captured tensor is not
// an ordinary mapped input, so normal producer/consumer fusion cannot inline
// normalization at both the current and partner channel positions. Recompute
// those two normalized scalars from raw inputs using the SAME explicit row
// sum. This removes the need to materialize a full normalized tensor solely
// for the partner read, without changing pairing or rounding boundaries.
//
// The rewrite runs on every backend after IREE's GlobalOptimization phase and
// before dispatch creation. It only constructs portable tensor/scalar IR;
// IREE still chooses the device schedule and whether the reduction and this
// epilogue share a dispatch. It does not merge Kashi segments or promise a
// particular kernel count. Keep unmatched operations and other live users.
//
// clang-format off
// Example (abridged Linalg IR; `...` omits maps, destinations, and scalar math).
// T counts input tokens, H independent heads, and D channels in each head.
// For this example D = 128 and F = 32 cosine/sine pairs rotate the first 64
// channels; the remaining 64 are normalized without rotation. These are
// illustrative program dimensions, not model-specific matcher constants.
// #full maps (t,h,c) -> (t,h,c), #row -> (t,h), #channel -> (c).
// %raw is [T,H,D] BF16, %gain is [D] FP32, and %sum is [T,H] FP32.
// %partner_idx and %factor_idx are [D] i64 index tables. %first is a [D] i1
// sign selector, and %active is a [D] i1 mask selecting the rotary prefix.
// Reusing these original operands preserves the program's pairing convention
// and position selection; the pass does not assume particular table contents.
// This example rounds after multiplying by gain; the matcher also supports
// normalization rounded to BF16 before the weight multiplication.
//
// Before:
//   %wide = linalg.generic ... ins(%raw : tensor<?x?x128xbf16>) {
//     ^bb0(%x: bf16, %dst: f32):
//       %xf = arith.extf %x : bf16 to f32
//       linalg.yield %xf : f32
//   } -> tensor<?x?x128xf32>
//   %squares = linalg.generic ... ins(%wide, %wide : ...) {
//     ... // arith.mulf: square each FP32 channel.
//   } -> tensor<?x?x128xf32>
//   %sum = linalg.generic ... ins(%squares : tensor<?x?x128xf32>) {
//     ... // Sum over c, with a zero-initialized [T,H] destination.
//   } -> tensor<?x?xf32>
//   %inverse = linalg.generic ... ins(%sum : tensor<?x?xf32>) {
//     ... // math.rsqrt(sum / 128.0 + epsilon).
//   } -> tensor<?x?xf32>
//   %norm = linalg.generic ... ins(%wide, %inverse, %gain : ...) {
//     ... // Multiply x * inverse * gain, then arith.truncf to BF16.
//   } -> tensor<?x?x128xbf16>
//   %partner = linalg.generic ...
//       ins(%partner_idx : tensor<128xi64>) outs(%head_tmp : ...) {
//     ^bb0(%pi: i64, %dst: bf16):
//       %t = linalg.index 0 : index
//       %h = linalg.index 1 : index
//       %p = arith.index_cast %pi : i64 to index
//       %v = tensor.extract %norm[%t, %h, %p] : tensor<?x?x128xbf16>
//       linalg.yield %v : bf16
//   } -> tensor<?x?x128xbf16>
//   %cos_full = linalg.generic ... ins(%factor_idx : tensor<128xi64>) {
//     ... // Gather compact %cos[T,F] factors for each output channel.
//   } -> tensor<?x128xf32>
//   %sin_full = linalg.generic ... ins(%factor_idx : tensor<128xi64>) {
//     ... // Gather compact %sin[T,F] factors with the same indices.
//   } -> tensor<?x128xf32>
//   %out = linalg.generic ... ins(%norm, %partner, %cos_full, %sin_full,
//                                 %first, %active : ...) {
//     ... // Rotate the prefix; select %norm for inactive tail channels.
//   } -> tensor<?x?x128xbf16>
//
// After:
//   %sum = linalg.generic {indexing_maps = [#full, #row],
//       iterator_types = ["parallel", "parallel", "reduction"]}
//       ins(%raw : tensor<?x?x128xbf16>) outs(%zero_rows : tensor<?x?xf32>) {
//     ^bb0(%x: bf16, %acc: f32):
//       %xf = arith.extf %x : bf16 to f32
//       %square = arith.mulf %xf, %xf : f32
//       %next = arith.addf %square, %acc : f32
//       linalg.yield %next : f32
//   } -> tensor<?x?xf32>
//   %out = linalg.generic {indexing_maps = [#full, #channel, #row,
//       #channel, #channel, #channel, #channel, #full],
//       iterator_types = ["parallel", "parallel", "parallel"]}
//       ins(%raw, %gain, %sum, %first, %partner_idx, %factor_idx, %active : ...)
//       outs(%head_tmp : tensor<?x?x128xbf16>) {
//     ^bb0(%x: bf16, %w: f32, %s: f32, %first_lane: i1,
//          %pi: i64, %fi: i64, %active_lane: i1, %dst: bf16):
//       ... // Normalize current x using rsqrt(s / 128.0 + epsilon) and w.
//       %lane = scf.if %active_lane -> (bf16) {
//         %t = linalg.index 0 : index
//         %h = linalg.index 1 : index
//         %p = arith.index_cast %pi : i64 to index
//         %f = arith.index_cast %fi : i64 to index
//         %px = tensor.extract %raw[%t, %h, %p] : tensor<?x?x128xbf16>
//         %pw = tensor.extract %gain[%p] : tensor<128xf32>
//         %cos_lane = tensor.extract %cos[%t, %f] : tensor<?x?xf32>
//         %sin_lane = tensor.extract %sin[%t, %f] : tensor<?x?xf32>
//         ... // Normalize px with the SAME row sum, then rotate both lanes.
//         scf.yield %rotated : bf16
//       } else {
//         scf.yield %normalized_current : bf16
//       }
//       linalg.yield %lane : bf16
//   } -> tensor<?x?x128xbf16>
// clang-format on
//
// The tail remains normalized, not copied from raw, and it performs no partner
// or factor-table reads. emitLane preserves the original BF16 rounding points
// in normalization and rotary products; roundBf16 uses explicit integer RNE
// arithmetic so later scalar promotion cannot erase those rounding boundaries.
// Compact factor tables may also have shape [T,1,F]; their broadcast head axis
// is indexed at zero. Raw heads may already be FP32 after a driver-side copy.
// Obsolete full-head intermediates are erased only if they have no other users.
Value buildEpilogue(linalg::GenericOp root, const Normalization &norm,
                    const Rotary &rope, const HeadMaps &maps) {
  OpBuilder b(root);
  Location loc = root.getLoc();
  auto type = cast<RankedTensorType>(root.getResult(0).getType());
  auto f32 = b.getF32Type();
  Value sums = buildRowSums(b, loc, norm, maps, type.getShape());
  Value width = arith::ConstantFloatOp::create(
      b, loc, f32, APFloat(static_cast<float>(type.getShape().back())));
  Value one = norm.addOne
                  ? arith::ConstantFloatOp::create(b, loc, f32, APFloat(1.0F))
                        .getResult()
                  : Value{};
  Value epsilon = arith::ConstantFloatOp::create(b, loc, f32, norm.epsilon);
  NormConstants constants{width, epsilon, one};
  SmallVector<Value, 7> operands{
      norm.raw,   norm.weight,          sums,
      rope.first, rope.partner.indices, rope.cos.indices};
  SmallVector<AffineMap, 8> indexing{maps.full,    maps.channel, maps.row,
                                     maps.channel, maps.channel, maps.channel};
  if (rope.active) {
    operands.push_back(rope.active);
    indexing.push_back(maps.channel);
  }
  indexing.push_back(maps.full);
  return linalg::GenericOp::create(
             b, loc, TypeRange{type}, operands, root.getOutputs(), indexing,
             ArrayRef<Iterator>{Iterator::parallel, Iterator::parallel,
                                Iterator::parallel},
             [&](OpBuilder &nb, Location at, ValueRange args) {
               Value lane = emitLane(nb, at, norm, rope, args, constants);
               linalg::YieldOp::create(nb, at, lane);
             })
      .getResult(0);
}

/// Match a channel's product with a factor broadcast over heads. The unit
/// head dimension may already have been dropped by GlobalOptimization.
arith::MulFOp matchFactorProduct(Value value, AffineMap full) {
  auto *ctx = value.getContext();
  auto token = getAffineDimExpr(0, ctx);
  auto channel = getAffineDimExpr(2, ctx);
  auto rank2 = AffineMap::get(3, 0, {token, channel}, ctx);
  if (auto product = elementwise<arith::MulFOp>(value, {full, rank2, full})) {
    return product;
  }
  auto rank3 = AffineMap::get(
      3, 0, {token, getAffineConstantExpr(0, ctx), channel}, ctx);
  return elementwise<arith::MulFOp>(value, {full, rank3, full});
}

/// Identify the normalized tail select so we fuse the final result, not its
/// internal rotary add, when both are candidates.
bool isRotaryTail(Operation *user, Value rotated, const HeadMaps &maps) {
  if (auto generic = dyn_cast<linalg::GenericOp>(user);
      generic && generic->getNumResults() == 1) {
    auto select = elementwise<arith::SelectOp>(
        generic.getResult(0), {maps.channel, maps.full, maps.full, maps.full});
    return select && inputs(select)[1] == rotated;
  }
  return false;
}

/// Return a replacement for the matched rotation, or an empty Value to skip it.
/// Require a rank-three BF16 result [tokens, heads, channels], a positive
/// static channel count, and no result encoding (extra tensor layout metadata).
/// Token/head counts may be dynamic. Helpers also prove matching indexing,
/// a shared normalized source, identical cosine/sine index operands, and the
/// supported default-precision normalization recipe. Reuse masks and indices;
/// no model name, head width, rotary-prefix length, or GPU architecture is
/// hardcoded. When a tail select exists, rewrite that final result rather than
/// its internal add so channels outside the rotation stay normalized.
Value fuse(linalg::GenericOp root) {
  if (root->getNumResults() != 1 || root.getNumParallelLoops() != 3) {
    return {};
  }
  auto type = dyn_cast<RankedTensorType>(root.getResult(0).getType());
  if (!type || type.getRank() != 3 || !type.getElementType().isBF16() ||
      type.getShape().back() <= 0 || type.getEncoding()) {
    return {};
  }
  auto *ctx = root.getContext();
  auto full = AffineMap::getMultiDimIdentityMap(3, ctx);
  auto channel = AffineMap::get(3, 0, getAffineDimExpr(2, ctx));
  auto row = AffineMap::get(
      3, 0, {getAffineDimExpr(0, ctx), getAffineDimExpr(1, ctx)}, ctx);
  auto select = elementwise<arith::SelectOp>(root.getResult(0),
                                             {channel, full, full, full});
  Value result = root.getResult(0);
  Value rotated = select ? inputs(select)[1] : result;
  auto add = elementwise<arith::AddFOp>(rotated, {full, full, full});
  if (!add) {
    return {};
  }
  auto signedCross =
      elementwise<arith::SelectOp>(inputs(add)[1], {channel, full, full, full});
  if (!signedCross) {
    return {};
  }
  auto sign = inputs(signedCross);
  auto negate = elementwise<arith::NegFOp>(sign[1], {full, full});
  if (!negate || inputs(negate)[0] != sign[2]) {
    return {};
  }
  auto direct = matchFactorProduct(inputs(add)[0], full);
  auto cross = matchFactorProduct(sign[2], full);
  if (!direct || !cross) {
    return {};
  }
  Value normalized = inputs(direct)[0];
  HeadMaps maps{full, channel, row};
  if (select ? inputs(select)[2] != normalized
             : llvm::any_of(result.getUsers(), [&](Operation *user) {
                 return isRotaryTail(user, result, maps);
               })) {
    return {};
  }
  Gather partner = matchGather(inputs(cross)[0]);
  Gather cos = matchGather(inputs(direct)[1]);
  Gather sin = matchGather(inputs(cross)[1]);
  if (partner.source != normalized || !cos.source || !sin.source ||
      cos.indices != sin.indices) {
    return {};
  }
  auto norm = matchNormalization(normalized, maps);
  if (!norm) {
    return {};
  }
  Value active = select ? inputs(select)[0] : Value{};
  return buildEpilogue(root, *norm, {partner, cos, sin, active, sign[0]}, maps);
}

/// Erase unused producers without deleting values still needed by other users.
/// Follow both explicit operands and values captured from enclosing regions:
/// tensor.extract can keep an old normalized tensor alive without listing it
/// as a linalg input. Restrict cleanup to the same block as the removed op.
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

struct FuseWholeHeadRope final
    : PassWrapper<FuseWholeHeadRope, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseWholeHeadRope)

  /// Identify the pass run between global optimization and dispatch creation.
  StringRef getArgument() const override {
    return "kashi-fuse-whole-head-rope";
  }
  /// Describe the reduction/rotation dataflow rewrite.
  StringRef getDescription() const override {
    return "Fuse last-axis RMSNorm and rotary embedding by reading raw partner "
           "lanes";
  }
  /// Load the operation dialects constructed by the new epilogue.
  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<arith::ArithDialect, linalg::LinalgDialect, math::MathDialect,
                scf::SCFDialect, tensor::TensorDialect>();
  }
  /// Collect candidates before mutating; erase dead producers after matching.
  void runOnOperation() override {
    SmallVector<linalg::GenericOp> candidates;
    getOperation().walk(
        [&](linalg::GenericOp op) { candidates.push_back(op); });
    SmallVector<Operation *> replaced;
    for (auto op : candidates) {
      if (Value replacement = fuse(op)) {
        op.getResult(0).replaceAllUsesWith(replacement);
        replaced.push_back(op);
      }
    }
    for (Operation *op : llvm::reverse(replaced)) {
      eraseDeadChain(op);
    }
  }
};
} // namespace

std::unique_ptr<mlir::Pass> kashi::createFuseWholeHeadRopePass() {
  return std::make_unique<FuseWholeHeadRope>();
}
