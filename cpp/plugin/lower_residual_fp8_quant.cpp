#include "fuse_residual_fp8_quant.h"

#include <string>
#include <string_view>

#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenDialect.h"
#include "iree/compiler/Codegen/Dialect/GPU/IR/IREEGPUDialect.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "mlir/Dialect/Arith/IR/ArithDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/LinalgDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/TorchConversion/IR/TorchConversionDialect.h"
#include "torch-mlir/Dialect/TorchConversion/IR/TorchConversionOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace {
using namespace mlir;
using namespace mlir::torch;

constexpr std::string_view epilogueTemplate =
#include "residual_fp8_quant.mlir.inc"
    ;

void substitute(std::string &assembly, std::string_view key,
                std::string_view value) {
  size_t offset = 0;
  while ((offset = assembly.find(key, offset)) != std::string::npos) {
    assembly.replace(offset, key.size(), value);
    offset += value.size();
  }
}

RankedTensorType builtinType(Type type) {
  auto tensor = cast<Torch::ValueTensorType>(type);
  auto shape = llvm::map_to_vector(tensor.getSizes(), [](int64_t dim) {
    return dim == Torch::kUnknownSize ? ShapedType::kDynamic : dim;
  });
  return RankedTensorType::get(shape, tensor.getDtype());
}

LogicalResult lower(Torch::OperatorOp op) {
  auto width = cast<Torch::ValueTensorType>(op->getOperand(0).getType())
                   .getSizes()
                   .back();
  OpBuilder builder(op);
  auto epsilon = op->getOperand(3).getDefiningOp<Torch::ConstantFloatOp>();
  auto epsilonF32 =
      static_cast<float>(epsilon.getValueAttr().getValueAsDouble());
  auto epsilonAttr = builder.getF32FloatAttr(epsilonF32);
  auto epsilonBits = epsilonAttr.getValue().bitcastToAPInt().getZExtValue();
  std::string assembly(epilogueTemplate);
  substitute(assembly, "$width", std::to_string(width));
  substitute(assembly, "$groups", std::to_string(width / 128));
  substitute(assembly, "$epsilon", "0x" + llvm::utohexstr(epsilonBits));
  auto module = parseSourceString<ModuleOp>(assembly, op.getContext());
  if (!module) {
    return op.emitOpError("could not parse the residual FP8 epilogue");
  }
  auto function = *module->getOps<func::FuncOp>().begin();
  Block &body = function.getBody().front();
  Location loc = op.getLoc();
  IRMapping mapping;
  for (auto [input, argument] :
       llvm::zip(op->getOperands().take_front(3), body.getArguments())) {
    Value tensor = TorchConversion::ToBuiltinTensorOp::create(
        builder, loc, builtinType(input.getType()), input);
    if (tensor.getType() != argument.getType()) {
      tensor = tensor::CastOp::create(builder, loc, argument.getType(), tensor);
    }
    mapping.map(argument, tensor);
  }
  for (auto &operation : body.without_terminator()) {
    builder.clone(operation, mapping)->setLoc(loc);
  }
  for (auto [result, output] :
       llvm::zip(op->getResults(), body.getTerminator()->getOperands())) {
    Value tensor = mapping.lookup(output);
    auto type = builtinType(result.getType());
    if (tensor.getType() != type) {
      tensor = tensor::CastOp::create(builder, loc, type, tensor);
    }
    result.replaceAllUsesWith(TorchConversion::FromBuiltinTensorOp::create(
        builder, loc, result.getType(), tensor));
  }
  op.erase();
  return success();
}

struct LowerResidualFp8Quant final
    : PassWrapper<LowerResidualFp8Quant, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerResidualFp8Quant)
  StringRef getArgument() const override {
    return "kashi-lower-residual-fp8-quant";
  }
  StringRef getDescription() const override {
    return "Lower the outlined residual FP8 epilogue to IREE LinalgExt";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    using namespace iree_compiler::IREE;
    registry.insert<
        arith::ArithDialect, func::FuncDialect, linalg::LinalgDialect,
        math::MathDialect, tensor::TensorDialect,
        TorchConversion::TorchConversionDialect, Codegen::IREECodegenDialect,
        GPU::IREEGPUDialect, LinalgExt::IREELinalgExtDialect>();
  }
  void runOnOperation() override {
    for (auto op : llvm::make_early_inc_range(
             getOperation().getOps<Torch::OperatorOp>())) {
      if (kashi::isFusedResidualFp8Quant(*op) && failed(lower(op))) {
        return signalPassFailure();
      }
    }
  }
};

struct TileResidualFp8Quant final
    : PassWrapper<TileResidualFp8Quant, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileResidualFp8Quant)
  StringRef getArgument() const override {
    return "kashi-tile-residual-fp8-quant";
  }
  StringRef getDescription() const override {
    return "Tile and inline the residual FP8 custom op before GPU lowering";
  }
  void runOnOperation() override {
    using iree_compiler::IREE::LinalgExt::CustomOp;
    auto function = getOperation();
    if (llvm::none_of(function.getOps<CustomOp>(), [](CustomOp op) {
          return op->hasAttr("kashi.residual_fp8_quant");
        })) {
      return;
    }
    OpPassManager pipeline(func::FuncOp::getOperationName());
    std::string parseErrors;
    llvm::raw_string_ostream errorStream(parseErrors);
    if (failed(parsePassPipeline(
            "iree-codegen-tile-and-distribute-to-workgroups-using-forall-op,"
            "iree-linalg-ext-decompose-aggregated-ops{filter-ops=iree_linalg_"
            "ext.custom_op},"
            "canonicalize,cse",
            pipeline, errorStream))) {
      function.emitError("could not parse residual FP8 tiling pipeline: ")
          << StringRef(parseErrors).trim();
      return signalPassFailure();
    }
    if (failed(runPipeline(pipeline, function))) {
      signalPassFailure();
    }
  }
};
} // namespace

void kashi::registerResidualFp8QuantLoweringPasses() {
  PassRegistration<LowerResidualFp8Quant>();
  PassRegistration<TileResidualFp8Quant>();
}
