#include "../plugin/localize_index_generators.h"
#include "../plugin/torch_ir_utils.h"

#include <string>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h" // IWYU pragma: keep
#include "mlir/Pass/PassManager.h"
#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"

namespace {
using namespace mlir;
using namespace mlir::torch::Torch;

TEST_CASE("Index generators stay local without changing observed values",
          "[index-generators]") {
  const std::string kind = GENERATE("unit", "stepped", "runtime", "observed",
                                    "zeros", "empty", "new-empty");
  const bool runtime = kind == "runtime";
  const bool observed = kind == "observed";
  const bool stepped = kind == "stepped";
  const int64_t start = stepped ? 1 : 0;
  const int64_t step = stepped ? 2 : 1;
  const std::string width = stepped ? "4" : "8";
  const std::string indicesType = "!torch.vtensor<[" + width + "],si64>";
  const std::string maskType = "!torch.vtensor<[" + width + "],i1>";
  const std::string resultType = "!torch.vtensor<[2," + width + "],f32>";
  const std::string lanes =
      runtime
          ? "%lanes = torch.aten.add.Scalar %runtime, %zero, %one : " +
                indicesType + ", !torch.int, !torch.int -> " + indicesType
          : "%lanes = torch.aten.arange.start_step %start, %eight, %step, "
            "%dtype, %none, %cpu, %none : !torch.int, !torch.int, !torch.int, "
            "!torch.int, !torch.none, !torch.Device, !torch.none -> " +
                indicesType;
  const std::string barrierName = kind == "zeros" ? "torch.aten.zeros"
                                  : kind == "empty"
                                      ? "torch.aten.empty.memory_format"
                                  : kind == "new-empty" ? "torch.aten.new_empty"
                                                        : "torch.operator";
  const std::string barrierIR =
      kind == "zeros"
          ? "%allocation = torch.aten.zeros %shape, %none, %none, %cpu, %none "
            ": !torch.list<int>, !torch.none, !torch.none, !torch.Device, "
            "!torch.none -> !torch.vtensor<[1,8],f32>\n"
      : kind == "empty"
          ? "%allocation = torch.aten.empty.memory_format %shape, %none, "
            "%none, %cpu, %none, %none : !torch.list<int>, !torch.none, "
            "!torch.none, !torch.Device, !torch.none, !torch.none -> "
            "!torch.vtensor<[1,8],f32>\n"
      : kind == "new-empty"
          ? "%allocation = torch.aten.new_empty %x, %shape, %none, %none, "
            "%none, %none : !torch.vtensor<[2,8],f32>, !torch.list<int>, "
            "!torch.none, !torch.none, !torch.none, !torch.none -> "
            "!torch.vtensor<[1,8],f32>\n"
          : std::string("torch.operator \"torch.test.barrier\"(") +
                (observed ? "%indices" : "%q") + ") : (" +
                (observed ? indicesType : resultType) + ") -> ()\n";
  const std::string source =
      "module { func.func @main(%x: !torch.vtensor<[2,8],f32>, %runtime: " +
      indicesType + ") -> (" + resultType + ", " + resultType + ", " +
      indicesType +
      ") {\n"
      "%zero = torch.constant.int 0\n"
      "%one = torch.constant.int 1\n"
      "%three = torch.constant.int 3\n"
      "%eight = torch.constant.int 8\n"
      "%dtype = torch.constant.int 4\n"
      "%none = torch.constant.none\n"
      "%cpu = torch.constant.device \"cpu\"\n"
      "%shape = torch.prim.ListConstruct %one, %eight : (!torch.int, "
      "!torch.int) -> !torch.list<int>\n"
      "%start = torch.constant.int " +
      std::to_string(start) +
      "\n"
      "%step = torch.constant.int " +
      std::to_string(step) + "\n" + lanes +
      "\n"
      "%indices = torch.aten.remainder.Scalar %lanes, %three : " +
      indicesType + ", !torch.int -> " + indicesType +
      "\n"
      "%mask = torch.aten.lt.Scalar %lanes, %three : " +
      indicesType + ", !torch.int -> " + maskType +
      "\n"
      "%q = torch.aten.index_select %x, %one, %indices : "
      "!torch.vtensor<[2,8],f32>, !torch.int, " +
      indicesType + " -> " + resultType + "\n" + barrierIR +
      "%k = torch.aten.index_select %x, %one, %indices : "
      "!torch.vtensor<[2,8],f32>, !torch.int, " +
      indicesType + " -> " + resultType +
      "\n"
      "%out = torch.aten.where.self %mask, %q, %k : " +
      maskType + ", " + resultType + ", " + resultType + " -> " + resultType +
      "\n"
      "return %q, %out, %indices : " +
      resultType + ", " + resultType + ", " + indicesType + "\n} }";
  MLIRContext context;
  context.loadDialect<func::FuncDialect, TorchDialect>();
  auto module = parseSourceString<ModuleOp>(source, &context);
  REQUIRE(module);
  PassManager manager(&context);
  std::uint64_t applications = 0;
  manager.addPass(kashi::createLocalizeIndexGeneratorsPass(&applications));
  REQUIRE(succeeded(manager.run(*module)));
  REQUIRE(applications == (runtime ? 0 : observed ? 1 : 2));

  auto function = *module->getOps<func::FuncOp>().begin();
  auto reads = llvm::to_vector(function.front().getOps<AtenIndexSelectOp>());
  REQUIRE(reads.size() == 2);
  Operation *barrier = nullptr;
  for (Operation &op : function.front()) {
    if (op.getName().getStringRef() == barrierName) {
      barrier = &op;
      break;
    }
  }
  REQUIRE(barrier);
  auto returned = cast<func::ReturnOp>(function.front().getTerminator());
  // Returning an index tensor keeps the original value alive even when the
  // later gather uses a local generator. Never rewrite an observable result.
  REQUIRE(returned.getOperand(2) == reads[0].getIndex());
  if (runtime || observed) {
    REQUIRE(reads[1].getIndex() == reads[0].getIndex());
  } else {
    REQUIRE(reads[1].getIndex() != reads[0].getIndex());
    auto remainder = reads[1].getIndex().getDefiningOp<AtenRemainderScalarOp>();
    REQUIRE(remainder);
    REQUIRE(barrier->isBeforeInBlock(remainder));
    auto range = remainder.getSelf().getDefiningOp<AtenArangeStartStepOp>();
    REQUIRE(range);
    REQUIRE(barrier->isBeforeInBlock(range));
    REQUIRE(kashi::torch_ir::constantInt(range.getStart()) == start);
    REQUIRE(kashi::torch_ir::constantInt(range.getStep()) == step);
    REQUIRE(kashi::torch_ir::constantInt(range.getEnd()) == 8);
    REQUIRE(kashi::torch_ir::constantInt(remainder.getOther()) == 3);
  }
  auto where = *function.front().getOps<AtenWhereSelfOp>().begin();
  auto mask = where.getCondition().getDefiningOp<AtenLtScalarOp>();
  REQUIRE(mask);
  if (runtime) {
    REQUIRE(mask->isBeforeInBlock(barrier));
  } else {
    REQUIRE(barrier->isBeforeInBlock(mask));
    // The local mask and the local gather share a range rather than launching
    // independent copies of the same index-generation computation.
    if (!observed) {
      auto remainder =
          reads[1].getIndex().getDefiningOp<AtenRemainderScalarOp>();
      REQUIRE(mask.getSelf() == remainder.getSelf());
    }
  }
}
} // namespace
