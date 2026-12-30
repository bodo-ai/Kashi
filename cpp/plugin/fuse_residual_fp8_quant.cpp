#include "fuse_residual_fp8_quant.h"
#include "../lib/iree_dtype_cast.h"
#include "optimization_pass.h"
#include "torch_ir_utils.h"

#include <cmath>

#include "llvm/ADT/SetVector.h"

namespace {
using namespace mlir;
using namespace mlir::torch::Torch;
using namespace kashi::torch_ir;

constexpr StringLiteral quantName = "torch.vllm.rocm_aiter_group_fp8_quant";
constexpr StringLiteral fusedName = "torch.kashi.residual_rms_fp8_quant";

bool constantBool(Value value, bool expected) {
  bool actual;
  return matchPattern(value, m_TorchConstantBool(&actual)) &&
         actual == expected;
}

std::optional<double> scalar(Value value) {
  if (auto literal = value.getDefiningOp<ConstantFloatOp>()) {
    return literal.getValueAttr().getValueAsDouble();
  }
  return constantInt(value);
}

Operation *unscaledAdd(Value value) {
  auto *op = value.getDefiningOp();
  if (!op || !isa<AtenAddScalarOp, AtenAddTensorOp>(op) ||
      constantInt(op->getOperand(2)) != 1) {
    return nullptr;
  }
  return op;
}

AtenToDtypeOp castTo(Value value, Type dtype) {
  auto cast = value.getDefiningOp<AtenToDtypeOp>();
  auto tensor = dyn_cast<ValueTensorType>(value.getType());
  if (!cast || !tensor || !tensor.hasDtype() || tensor.getDtype() != dtype ||
      !kashi::isLayoutPreservingDtypeCast(cast, dtype) ||
      !constantBool(cast.getNonBlocking(), false) ||
      !constantBool(cast.getCopy(), false) ||
      !isa<torch::Torch::NoneType>(cast.getMemoryFormat().getType())) {
    return {};
  }
  return cast;
}

ValueTensorType ranked(Value value, Type dtype, size_t rank) {
  auto tensor = dyn_cast<ValueTensorType>(value.getType());
  return tensor && tensor.hasDtype() && tensor.getDtype() == dtype &&
                 tensor.hasSizes() && tensor.getSizes().size() == rank
             ? tensor
             : ValueTensorType{};
}

// Torch MLIR uses '?' for any symbolic extent, not just equal extents.
// Compare importer-supplied row identities rather than equating two '?'.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
bool sameRows(AtenToDtypeOp x, AtenToDtypeOp residual, int64_t rows) {
  if (rows != kUnknownSize) {
    return true;
  }
  auto id = x->getAttrOfType<IntegerAttr>("kashi.source_row_id");
  return id && id == residual->getAttr("kashi.source_row_id");
}

/// Replace the closed chain without moving a read across a possible write.
/// Before: sum = f32(x) + f32(residual); new_residual = bf16(sum)
///         q, scales = group_quant(bf16(rms(sum) * (1 + f32(weight))))
/// After:  q, scales, new_residual = residual_rms_fp8_quant(x, residual,
/// weight, eps)
bool fuse(OperatorOp quant) {
  if (quant->getNumOperands() != 3 || quant->getNumResults() != 2 ||
      constantInt(quant->getOperand(1)) != 128 ||
      !constantBool(quant->getOperand(2), false)) {
    return false;
  }
  auto *context = quant.getContext();
  Type bf16 = BFloat16Type::get(context), f32 = Float32Type::get(context);
  Value activation = quant->getOperand(0);
  auto view = activation.getDefiningOp<AtenViewOp>();
  auto rounded = castTo(view ? view.getSelf() : activation, bf16);
  auto weighted = rounded ? rounded.getSelf().getDefiningOp<AtenMulTensorOp>()
                          : AtenMulTensorOp{};
  if (!weighted) {
    return false;
  }
  auto *offset = unscaledAdd(weighted.getOther());
  Value unit = weighted.getSelf();
  auto invMul = unit.getDefiningOp<AtenMulTensorOp>();
  auto inverse =
      invMul ? invMul.getOther().getDefiningOp<AtenRsqrtOp>() : AtenRsqrtOp{};
  auto *epsAdd = inverse ? unscaledAdd(inverse.getSelf()) : nullptr;
  if (!offset || scalar(offset->getOperand(1)) != 1.0 || !epsAdd) {
    return false;
  }
  auto epsilon = scalar(epsAdd->getOperand(1));
  auto mean = epsAdd->getOperand(0).getDefiningOp<AtenMeanDimOp>();
  if (!epsilon || !std::isfinite(*epsilon) || *epsilon <= 0 || !mean ||
      !constantBool(mean.getKeepdim(), true) ||
      !isa<torch::Torch::NoneType>(mean.getDtype().getType())) {
    return false;
  }
  auto dims = mean.getDim().getDefiningOp<PrimListConstructOp>();
  auto square = mean.getSelf().getDefiningOp<AtenPowTensorScalarOp>();
  Value sum = invMul.getSelf();
  auto add = sum.getDefiningOp<AtenAddTensorOp>();
  if (!dims || dims->getNumOperands() != 1 ||
      normalizeAxis(dims->getOperand(0), 2) != 1 ||
      isListPotentiallyMutated(mean.getDim()) || !square ||
      square.getSelf() != sum || scalar(square.getExponent()) != 2.0 || !add ||
      constantInt(add.getAlpha()) != 1) {
    return false;
  }

  auto x = castTo(add.getSelf(), f32);
  auto residual = castTo(add.getOther(), f32);
  auto weight = castTo(offset->getOperand(0), f32);
  if (!x || !residual || !weight) {
    return false;
  }
  auto device = x->getAttrOfType<StringAttr>("kashi.dense_cast_source_device");
  auto xType = ranked(x.getSelf(), bf16, 2);
  auto weightType = ranked(weight.getSelf(), bf16, 1);
  if (!device ||
      device != residual->getAttr("kashi.dense_cast_source_device") ||
      device != weight->getAttr("kashi.dense_cast_source_device") || !xType ||
      xType != residual.getSelf().getType() || !weightType ||
      !sameRows(x, residual, xType.getSizes().front())) {
    return false;
  }
  auto [rows, width] =
      std::pair{xType.getSizes().front(), xType.getSizes().back()};
  auto quantType =
      ranked(quant->getResult(0), Float8E4M3FNUZType::get(context), 2);
  auto scaleType = ranked(quant->getResult(1), f32, 2);
  if (width <= 0 || width > 8192 || width % 128 ||
      weightType.getSizes().front() != width || activation.getType() != xType ||
      !quantType || quantType.getSizes() != xType.getSizes() || !scaleType ||
      scaleType.getSizes().front() != rows ||
      scaleType.getSizes().back() != width / 128) {
    return false;
  }
  if (view) {
    auto shape = view.getSize().getDefiningOp<PrimListConstructOp>();
    if (!view->hasAttr("kashi.dense_view") || !shape ||
        shape->getNumOperands() != 2 ||
        constantInt(shape->getOperand(0)) != -1 ||
        constantInt(shape->getOperand(1)) != width ||
        isListPotentiallyMutated(view.getSize())) {
      return false;
    }
  }

  // Each eliminated normalization value must be private to this quantizer.
  for (Operation *op : {square.getOperation(), mean.getOperation(), epsAdd,
                        inverse.getOperation(), invMul.getOperation(),
                        weighted.getOperation(), rounded.getOperation(),
                        view ? view.getOperation() : rounded.getOperation()}) {
    if (!op->hasOneUse()) {
      return false;
    }
  }
  AtenToDtypeOp roundedResidual;
  for (Operation *user : sum.getUsers()) {
    if (user == square.getOperation() || user == invMul.getOperation()) {
      continue;
    }
    if (roundedResidual || user->getNumResults() != 1 ||
        user->getResult(0).getType() != xType) {
      return false;
    }
    roundedResidual = castTo(user->getResult(0), bf16);
    if (!roundedResidual ||
        llvm::any_of(roundedResidual->getUsers(), [&](Operation *reader) {
          return !quant->isBeforeInBlock(reader);
        })) {
      return false;
    }
  }
  if (!roundedResidual) {
    return false;
  }

  // The fused call reads raw BF16 inputs at the later quantizer position.
  Operation *first = x;
  for (Operation *cast : {residual.getOperation(), weight.getOperation()}) {
    if (cast->isBeforeInBlock(first)) {
      first = cast;
    }
  }
  for (Operation *op = first->getNextNode(); op != quant;
       op = op->getNextNode()) {
    if (isa<OperatorOp>(op) ||
        (!op->hasTrait<torch::Torch::OpTrait::ReadOnly>() &&
         !isMemoryEffectFree(op))) {
      return false;
    }
  }

  OpBuilder builder(quant);
  Value eps = ConstantFloatOp::create(builder, quant.getLoc(),
                                      builder.getF64FloatAttr(*epsilon));
  OperationState fused(quant.getLoc(), OperatorOp::getOperationName());
  fused.addAttribute("name", builder.getStringAttr(fusedName));
  fused.addAttribute("kashi.schema_fresh_results", builder.getUnitAttr());
  fused.addAttribute("kashi.schema_mutable_operands",
                     builder.getDenseI64ArrayAttr({}));
  fused.addOperands({x.getSelf(), residual.getSelf(), weight.getSelf(), eps});
  fused.addTypes({quantType, scaleType, xType});
  auto *replacement = builder.create(fused);
  quant->getResult(0).replaceAllUsesWith(replacement->getResult(0));
  quant->getResult(1).replaceAllUsesWith(replacement->getResult(1));
  roundedResidual.getResult().replaceAllUsesWith(replacement->getResult(2));
  quant.erase();
  roundedResidual.erase();

  // Torch views and dtype casts are conservatively effectful to generic DCE.
  // These exact forms only read or allocate; erase dead users before producers.
  llvm::SmallSetVector<Operation *, 16> deadChain;
  if (view) {
    deadChain.insert(view);
  }
  for (Operation *op :
       {rounded.getOperation(), weighted.getOperation(), invMul.getOperation(),
        inverse.getOperation(), epsAdd, mean.getOperation(),
        square.getOperation(), offset, add.getOperation(),
        weight.getOperation(), x.getOperation(), residual.getOperation()}) {
    deadChain.insert(op);
  }
  for (Operation *op : deadChain) {
    if (op->use_empty()) {
      op->erase();
    }
  }
  return true;
}

struct FuseResidualFp8Quant final
    : kashi::OptimizationPass<FuseResidualFp8Quant> {
  explicit FuseResidualFp8Quant(std::uint64_t *applications = nullptr)
      : OptimizationPass(applications) {}
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseResidualFp8Quant)

  /// Identify the pass in the checkpoint pipeline and optimization report.
  StringRef getArgument() const override {
    return "kashi-fuse-residual-fp8-quant";
  }
  /// Describe the native replacement without exposing runtime implementation
  /// details.
  StringRef getDescription() const override {
    return "Fuse ROCm residual RMS normalization with group FP8 quantization";
  }
  /// Visit only straight-line functions, where the read-movement check applies.
  void runOnOperation() override {
    if (!getOperation()->hasAttr("kashi.enable_residual_fp8_quant")) {
      return;
    }
    for (auto function : getOperation().getOps<func::FuncOp>()) {
      auto *body = getStraightLineBody(function);
      if (!body) {
        continue;
      }
      for (auto quant :
           llvm::make_early_inc_range(body->getOps<OperatorOp>())) {
        if (quant->getAttrOfType<StringAttr>("name").getValue() == quantName) {
          recordApplication(fuse(quant));
        }
      }
    }
  }
};
} // namespace

bool kashi::isFusedResidualFp8Quant(mlir::Operation &op) {
  auto marker = mlir::dyn_cast<OperatorOp>(&op);
  return marker && marker.getName() == fusedName;
}

std::unique_ptr<mlir::Pass>
kashi::createFuseResidualFp8QuantPass(std::uint64_t *applications) {
  return std::make_unique<FuseResidualFp8Quant>(applications);
}
