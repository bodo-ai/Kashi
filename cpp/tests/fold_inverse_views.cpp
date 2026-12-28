#include "../plugin/fold_inverse_views.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <string>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h" // IWYU pragma: keep
#include "mlir/Pass/PassManager.h"
#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"

namespace {
using namespace mlir;
using namespace mlir::torch::Torch;

TEST_CASE("Inverse views preserve inferred and runtime-selected shape queries",
          "[inverse-views]") {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, TorchDialect>();
  const bool specialized = GENERATE(false, true);
  const bool queriesAfterView = GENERATE(false, true);
  std::string assembly = R"mlir(
    func.func @main(%x: !torch.vtensor<[2,?,4],f32>, %axis: !torch.int) -> (!torch.vtensor<[2,?,4],f32>, !torch.list<int>, !torch.int, !torch.int, !torch.int) {
      %infer = torch.constant.int -1
      %two = torch.constant.int 2
      %four = torch.constant.int 4
      %eight = torch.constant.int 8
      %minus_two = torch.constant.int -2
      %flat_shape = torch.prim.ListConstruct %infer, %eight : (!torch.int, !torch.int) -> !torch.list<int>
      %head_shape = torch.prim.ListConstruct %two, %infer, %four : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
      %flat = torch.aten.view %x, %flat_shape {kashi.dense_view} : !torch.vtensor<[2,?,4],f32>, !torch.list<int> -> !torch.vtensor<[?,8],f32>
      BEFORE
      %heads = torch.aten.view %flat, %head_shape {kashi.dense_view} : !torch.vtensor<[?,8],f32>, !torch.list<int> -> !torch.vtensor<[2,?,4],f32>
      AFTER
      %out = torch.aten.neg %heads : !torch.vtensor<[2,?,4],f32> -> !torch.vtensor<[2,?,4],f32>
      return %out, %shape, %extent, %width, %runtime : !torch.vtensor<[2,?,4],f32>, !torch.list<int>, !torch.int, !torch.int, !torch.int
    }
  )mlir";
  const std::string queries = R"mlir(
      %shape = torch.aten.size %flat : !torch.vtensor<[?,8],f32> -> !torch.list<int>
      %extent = torch.aten.size.int %flat, %minus_two : !torch.vtensor<[?,8],f32>, !torch.int -> !torch.int
      %width = torch.aten.size.int %flat, %infer : !torch.vtensor<[?,8],f32>, !torch.int -> !torch.int
      %runtime = torch.aten.size.int %flat, %axis : !torch.vtensor<[?,8],f32>, !torch.int -> !torch.int
  )mlir";
  assembly.replace(assembly.find("BEFORE"), 6, queriesAfterView ? "" : queries);
  assembly.replace(assembly.find("AFTER"), 5, queriesAfterView ? queries : "");
  if (specialized) {
    for (auto offset = assembly.find('?'); offset != std::string::npos;
         offset = assembly.find('?', offset + 1)) {
      assembly.replace(offset, 1, "3");
    }
  }
  auto module = parseSourceString<ModuleOp>(assembly, &context);
  REQUIRE(module);
  PassManager manager(&context);
  manager.addPass(kashi::createFoldInverseViewsPass());
  REQUIRE(succeeded(manager.run(*module)));
  auto function = module->lookupSymbol<func::FuncOp>("main");
  auto results = function.front().getTerminator()->getOperands();
  auto output = results[0].getDefiningOp<AtenNegOp>();
  REQUIRE(output);
  CHECK(output.getSelf() == function.getArgument(0));
  auto shape = results[1].getDefiningOp<PrimListConstructOp>();
  REQUIRE(shape);
  REQUIRE(shape->getNumOperands() == 2);
  for (Value extent : {shape->getOperand(0), results[2]}) {
    if (specialized) {
      auto constant = extent.getDefiningOp<ConstantIntOp>();
      REQUIRE(constant);
      CHECK(constant.getValue() == 3);
    } else {
      auto query = extent.getDefiningOp<AtenSizeIntOp>();
      REQUIRE(query);
      CHECK(query.getSelf() == function.getArgument(0));
      auto axis = query.getDim().getDefiningOp<ConstantIntOp>();
      REQUIRE(axis);
      CHECK(axis.getValue() == 1);
    }
  }
  for (Value width : {shape->getOperand(1), results[3]}) {
    auto constant = width.getDefiningOp<ConstantIntOp>();
    REQUIRE(constant);
    CHECK(constant.getValue() == 8);
  }
  auto runtime = results[4].getDefiningOp<AtenSizeIntOp>();
  REQUIRE(runtime);
  CHECK(runtime.getDim() == function.getArgument(1));
  auto flat = runtime.getSelf().getDefiningOp<AtenViewOp>();
  REQUIRE(flat);
  CHECK(flat.getSelf() == function.getArgument(0));
}
} // namespace
