#include "fuse_whole_head_rope.h"
#include "optimization_pass.h"
#include "torch_ir_utils.h"

#include <optional>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"

namespace {
using namespace mlir;
using Iterator = utils::IteratorType;
using kashi::torch_ir::asF32;
using kashi::torch_ir::elementwise;
using kashi::torch_ir::eraseDeadChain;
using kashi::torch_ir::firstInput;
using kashi::torch_ir::floatConstant;
using kashi::torch_ir::Gather;
using kashi::torch_ir::hasDefaultFloatSemantics;
using kashi::torch_ir::inputs;
using kashi::torch_ir::matchGather;
using kashi::torch_ir::pointwise;
using kashi::torch_ir::roundBf16;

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

/// Index raw heads and broadcasts, with or without a singleton token axis.
struct HeadMaps {
  AffineMap full;
  AffineMap channel;
  AffineMap row;
};

/// Verify that the row sum squares the same head used by channel normalization.
bool isSumOfSquares(linalg::GenericOp sum, Value wide, const HeadMaps &maps) {
  if (!sum || sum.getNumDpsInputs() != 1 || sum.getNumDpsInits() != 1 ||
      sum.getIndexingMapsArray() != ArrayRef<AffineMap>{maps.full, maps.row}) {
    return false;
  }
  SmallVector<Iterator, 3> iterators(maps.full.getNumDims(),
                                     Iterator::parallel);
  iterators.back() = Iterator::reduction;
  if (sum.getIteratorTypesArray() != iterators) {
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
  auto rows =
      AffineMap::getMultiDimIdentityMap(maps.row.getNumResults(), context);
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
  SmallVector<Iterator, 3> iterators(shape.size(), Iterator::parallel);
  iterators.back() = Iterator::reduction;
  return linalg::GenericOp::create(
             b, loc, TypeRange{rowType}, ValueRange{norm.raw},
             ValueRange{filled}, ArrayRef<AffineMap>{maps.full, maps.row},
             iterators,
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
/// The inactive tail stays normalized. Substitute valid channel indices before
/// speculative reads so a masked, out-of-range index never reaches memory.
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
  auto rank = cast<RankedTensorType>(norm.raw.getType()).getRank();
  SmallVector<Value, 3> coordinates;
  for (int64_t axis = 0; axis < rank - 1; ++axis) {
    coordinates.push_back(linalg::IndexOp::create(b, loc, axis));
  }
  auto bf16 = b.getBF16Type();
  // Keep channel control flow out of the generic so GPU codegen can vectorize.
  // Nonempty factor rows allow harmless reads at zero for inactive channels;
  // leading coordinates still obey the original pointwise indexing contract.
  bool speculate =
      !rope.active ||
      (cast<RankedTensorType>(rope.cos.source.getType()).getShape().back() >
           0 &&
       cast<RankedTensorType>(rope.sin.source.getType()).getShape().back() > 0);
  auto rotate = [&]() {
    Value partner = args[4];
    Value factor = args[5];
    if (rope.active && speculate) {
      auto safeIndex = [&](Value index) -> Value {
        Value zero =
            arith::ConstantOp::create(b, loc, b.getZeroAttr(index.getType()));
        return arith::SelectOp::create(b, loc, args[6], index, zero);
      };
      partner = safeIndex(partner);
      factor = safeIndex(factor);
    }
    Value p = arith::IndexCastOp::create(b, loc, b.getIndexType(), partner);
    Value freq = arith::IndexCastOp::create(b, loc, b.getIndexType(), factor);
    coordinates.push_back(p);
    Value px = tensor::ExtractOp::create(b, loc, norm.raw, coordinates);
    Value pw = tensor::ExtractOp::create(b, loc, norm.weight, ValueRange{p});
    auto loadFactor = [&](Value source) {
      SmallVector<Value, 3> indices;
      // IREE removes the token coordinate from single-token decode tables.
      if (rank == 3) {
        indices.push_back(coordinates.front());
      }
      // The compact table may retain a broadcast head dimension.
      if (cast<RankedTensorType>(source.getType()).getRank() == rank) {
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
  if (speculate) {
    Value rotated = rotate();
    if (!rope.active) {
      return rotated;
    }
    Value tail = arith::TruncFOp::create(b, loc, bf16, direct);
    return arith::SelectOp::create(b, loc, args[6], rotated, tail);
  }
  // Empty or dynamically sized factor rows cannot justify speculative reads.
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
// vector's mean square. Rotary position encoding, or RoPE, then mixes pairs of
// channels using position-dependent cosine/sine coefficients. The epilogue is
// the per-channel computation after the sum-of-squares reduction.
//
// Tensor.extract in linalg.generic is not
// an ordinary mapped input, so normal producer/consumer fusion cannot inline
// normalization at both the current and partner channel positions. Recompute
// those two normalized scalars from raw inputs using the SAME explicit row
// sum. This removes the need to materialize a full normalized tensor solely
// for the partner read.
//
// Example (abridged Linalg IR; `...` omits maps, destinations, and scalar
// math). T counts input tokens, H independent heads, and D channels in each
// head. For this example D = 128 and F = 32 cosine/sine pairs rotate the first
// 64 channels; the remaining 64 are normalized without rotation. These are
// illustrative program dimensions, not model-specific matcher constants.
// #full maps (t,h,c) -> (t,h,c), #row -> (t,h), #channel -> (c).
// %raw is [T,H,D] BF16, %gain is [D] FP32, and %sum is [T,H] FP32.
// %partner_idx and %factor_idx are [D] i64 index tables. %first is a [D] i1
// sign selector, and %active is a [D] i1 mask selecting the rotary prefix.
// Reusing these original operands preserves the program's pairing convention
// and position selection.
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
//       ins(%raw, %gain, %sum, %first, %partner_idx, %factor_idx, %active :
//       ...) outs(%head_tmp : tensor<?x?x128xbf16>) {
//     ^bb0(%x: bf16, %w: f32, %s: f32, %first_lane: i1,
//          %pi: i64, %fi: i64, %active_lane: i1, %dst: bf16):
//       ... // Normalize current x using rsqrt(s / 128.0 + epsilon) and w.
//       %safe_pi = arith.select %active_lane, %pi, %zero : i64
//       %safe_fi = arith.select %active_lane, %fi, %zero : i64
//       %t = linalg.index 0 : index
//       %h = linalg.index 1 : index
//       %p = arith.index_cast %safe_pi : i64 to index
//       %f = arith.index_cast %safe_fi : i64 to index
//       %px = tensor.extract %raw[%t, %h, %p] : tensor<?x?x128xbf16>
//       %pw = tensor.extract %gain[%p] : tensor<128xf32>
//       %cos_lane = tensor.extract %cos[%t, %f] : tensor<?x32xf32>
//       %sin_lane = tensor.extract %sin[%t, %f] : tensor<?x32xf32>
//       ... // Normalize px with the SAME row sum, then rotate both lanes.
//       %lane = arith.select %active_lane, %rotated, %normalized_current
//       linalg.yield %lane : bf16
//   } -> tensor<?x?x128xbf16>
//
// The tail remains normalized, not copied from raw. For nonempty factor rows,
// inactive lanes use valid substitute indices and select the normalized tail,
// keeping the epilogue branch-free for GPU distribution and vectorization.
// Empty or dynamic factor rows retain conditional reads. emitLane preserves
// BF16 rounding in normalization and rotary products; roundBf16 uses integer
// RNE arithmetic so later scalar promotion cannot erase those rounding
// boundaries. Compact factor tables may also have shape [T,1,F]; their
// broadcast head axis is indexed at zero. Raw heads may already be FP32 after a
// driver-side copy. Obsolete full-head intermediates are erased only if they
// have no other users.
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
             SmallVector<Iterator, 3>(type.getRank(), Iterator::parallel),
             [&](OpBuilder &nb, Location at, ValueRange args) {
               Value lane = emitLane(nb, at, norm, rope, args, constants);
               linalg::YieldOp::create(nb, at, lane);
             })
      .getResult(0);
}

/// Match multiplication by a per-token factor broadcast across heads.
/// Factors may retain a singleton head axis; single-token decode can omit
/// the token axis from both tensors after GlobalOptimization folds it.
arith::MulFOp matchFactorProduct(Value value, AffineMap full) {
  auto *ctx = value.getContext();
  unsigned rank = full.getNumDims();
  auto channel = getAffineDimExpr(rank - 1, ctx);
  SmallVector<AffineExpr, 3> factors;
  if (rank == 3) {
    factors.push_back(getAffineDimExpr(0, ctx));
  }
  factors.push_back(channel);
  auto compact = AffineMap::get(rank, 0, factors, ctx);
  if (auto product = elementwise<arith::MulFOp>(value, {full, compact, full})) {
    return product;
  }
  factors.insert(factors.end() - 1, getAffineConstantExpr(0, ctx));
  auto broadcast = AffineMap::get(rank, 0, factors, ctx);
  return elementwise<arith::MulFOp>(value, {full, broadcast, full});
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
/// Require BF16 heads [tokens, heads, channels] or [heads, channels], a
/// positive static channel count, and no result encoding (extra tensor layout
/// metadata). IREE removes the token axis for single-token decode. Remaining
/// leading counts may be dynamic. Helpers also prove matching indexing, a
/// shared normalized source, identical cosine/sine index operands, and the
/// supported default-precision normalization recipe. Reuse masks and indices;
/// no model name, head width, rotary-prefix length, or GPU architecture is
/// hardcoded. When a tail select exists, rewrite that final result rather than
/// its internal add so channels outside the rotation stay normalized.
Value fuse(linalg::GenericOp root) {
  if (root->getNumResults() != 1) {
    return {};
  }
  auto type = dyn_cast<RankedTensorType>(root.getResult(0).getType());
  if (!type || (type.getRank() != 2 && type.getRank() != 3) ||
      root.getNumParallelLoops() != type.getRank() ||
      !type.getElementType().isBF16() || type.getShape().back() <= 0 ||
      type.getEncoding()) {
    return {};
  }
  unsigned rank = type.getRank();
  auto *ctx = root.getContext();
  auto full = AffineMap::getMultiDimIdentityMap(rank, ctx);
  auto channel = AffineMap::get(rank, 0, getAffineDimExpr(rank - 1, ctx));
  SmallVector<AffineExpr, 2> leading;
  for (unsigned axis = 0; axis < rank - 1; ++axis) {
    leading.push_back(getAffineDimExpr(axis, ctx));
  }
  auto row = AffineMap::get(rank, 0, leading, ctx);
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

struct FuseWholeHeadRope final : kashi::OptimizationPass<FuseWholeHeadRope> {
  explicit FuseWholeHeadRope(std::uint64_t *applications = nullptr)
      : OptimizationPass(applications) {}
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
        recordApplication();
      }
    }
    for (Operation *op : llvm::reverse(replaced)) {
      eraseDeadChain(op);
    }
  }
};
} // namespace

std::unique_ptr<mlir::Pass>
kashi::createFuseWholeHeadRopePass(std::uint64_t *applications) {
  return std::make_unique<FuseWholeHeadRope>(applications);
}
