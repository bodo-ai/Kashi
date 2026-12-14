#include "../plugin/redundant_resize.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <string>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SparseTensor/IR/SparseTensor.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h" // IWYU pragma: keep
#include "mlir/Pass/PassManager.h"
#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"

namespace {
using namespace mlir;
using namespace mlir::torch::Torch;

TEST_CASE("Redundant Torch resizes preserve shape, layout and live users",
          "[redundant-resize]") {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, sparse_tensor::SparseTensorDialect,
                      TorchDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    #sparse = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>
    func.func @static_shapes() -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[6],f32>, !torch.vtensor<[3,2],f32>) {
      %x = torch.vtensor.literal(dense<1.0> : tensor<2x3xf32>) : !torch.vtensor<[2,3],f32>
      %two = torch.constant.int 2
      %three = torch.constant.int 3
      %six = torch.constant.int 6
      %s0 = torch.prim.ListConstruct %two, %three : (!torch.int, !torch.int) -> !torch.list<int>
      %s1 = torch.prim.ListConstruct %two, %three : (!torch.int, !torch.int) -> !torch.list<int>
      %s2 = torch.prim.ListConstruct %six : (!torch.int) -> !torch.list<int>
      %s3 = torch.prim.ListConstruct %three, %two : (!torch.int, !torch.int) -> !torch.list<int>
      %id = torch.aten.reshape %x, %s0 : !torch.vtensor<[2,3],f32>, !torch.list<int> -> !torch.vtensor<[2,3],f32>
      %view = torch.aten.view %id, %s1 : !torch.vtensor<[2,3],f32>, !torch.list<int> -> !torch.vtensor<[2,3],f32>
      %neg = torch.aten.neg %view : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
      %flat = torch.aten.reshape %x, %s2 : !torch.vtensor<[2,3],f32>, !torch.list<int> -> !torch.vtensor<[6],f32>
      %out = torch.aten.reshape %flat, %s3 : !torch.vtensor<[6],f32>, !torch.list<int> -> !torch.vtensor<[3,2],f32>
      return %neg, %flat, %out : !torch.vtensor<[2,3],f32>, !torch.vtensor<[6],f32>, !torch.vtensor<[3,2],f32>
    }
    func.func @slices(%x: !torch.vtensor<[?],f32>, %end: !torch.int) -> (!torch.vtensor<[?],f32>, !torch.vtensor<[?],f32>, !torch.vtensor<[?],f32>) {
      %zero = torch.constant.int 0
      %one = torch.constant.int 1
      %two = torch.constant.int 2
      %size = torch.aten.size.int %x, %zero : !torch.vtensor<[?],f32>, !torch.int -> !torch.int
      %full = torch.aten.slice.Tensor %x, %zero, %zero, %size, %one : !torch.vtensor<[?],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?],f32>
      %unknown = torch.aten.slice.Tensor %x, %zero, %zero, %end, %one : !torch.vtensor<[?],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?],f32>
      %stepped = torch.aten.slice.Tensor %x, %zero, %zero, %size, %two : !torch.vtensor<[?],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?],f32>
      %a = torch.aten.neg %full : !torch.vtensor<[?],f32> -> !torch.vtensor<[?],f32>
      %b = torch.aten.neg %unknown : !torch.vtensor<[?],f32> -> !torch.vtensor<[?],f32>
      %c = torch.aten.neg %stepped : !torch.vtensor<[?],f32> -> !torch.vtensor<[?],f32>
      return %a, %b, %c : !torch.vtensor<[?],f32>, !torch.vtensor<[?],f32>, !torch.vtensor<[?],f32>
    }
    func.func @static_slices(%x: !torch.vtensor<[4],f32>) -> (!torch.vtensor<[4],f32>, !torch.vtensor<[2],f32>) {
      %zero = torch.constant.int 0
      %one = torch.constant.int 1
      %two = torch.constant.int 2
      %four = torch.constant.int 4
      %full = torch.aten.slice.Tensor %x, %zero, %zero, %four, %one : !torch.vtensor<[4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4],f32>
      %partial = torch.aten.slice.Tensor %x, %zero, %zero, %two, %one : !torch.vtensor<[4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2],f32>
      %a = torch.aten.neg %full : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
      %b = torch.aten.neg %partial : !torch.vtensor<[2],f32> -> !torch.vtensor<[2],f32>
      return %a, %b : !torch.vtensor<[4],f32>, !torch.vtensor<[2],f32>
    }
    func.func @dynamic_reshape(%x: !torch.vtensor<[?],f32>, %extent: !torch.int) -> (!torch.vtensor<[?],f32>, !torch.vtensor<[?],f32>) {
      %zero = torch.constant.int 0
      %contiguous = torch.aten.clone %x, %zero : !torch.vtensor<[?],f32>, !torch.int -> !torch.vtensor<[?],f32>
      %size = torch.aten.size.int %contiguous, %zero : !torch.vtensor<[?],f32>, !torch.int -> !torch.int
      %known_shape = torch.prim.ListConstruct %size : (!torch.int) -> !torch.list<int>
      %unknown_shape = torch.prim.ListConstruct %extent : (!torch.int) -> !torch.list<int>
      %known = torch.aten.reshape %contiguous, %known_shape : !torch.vtensor<[?],f32>, !torch.list<int> -> !torch.vtensor<[?],f32>
      %unknown = torch.aten.reshape %contiguous, %unknown_shape : !torch.vtensor<[?],f32>, !torch.list<int> -> !torch.vtensor<[?],f32>
      %a = torch.aten.neg %known : !torch.vtensor<[?],f32> -> !torch.vtensor<[?],f32>
      %b = torch.aten.neg %unknown : !torch.vtensor<[?],f32> -> !torch.vtensor<[?],f32>
      return %a, %b : !torch.vtensor<[?],f32>, !torch.vtensor<[?],f32>
    }
    func.func @unproven(%x: !torch.vtensor<[2,3],f32>, %mutable: !torch.tensor<[2,3],f32>, %update: !torch.vtensor<[2,3],f32>) -> (!torch.vtensor<[2,3],f32>, !torch.tensor<[2,3],f32>, !torch.vtensor<[2,3],f32>) {
      %zero = torch.constant.int 0
      %one = torch.constant.int 1
      %two = torch.constant.int 2
      %three = torch.constant.int 3
      %six = torch.constant.int 6
      %s0 = torch.prim.ListConstruct %six : (!torch.int) -> !torch.list<int>
      %s1 = torch.prim.ListConstruct %two, %three : (!torch.int, !torch.int) -> !torch.list<int>
      %s2 = torch.prim.ListConstruct %two, %three : (!torch.int, !torch.int) -> !torch.list<int>
      %flat = torch.aten.reshape %x, %s0 : !torch.vtensor<[2,3],f32>, !torch.list<int> -> !torch.vtensor<[6],f32>
      %view = torch.aten.view %flat, %s1 : !torch.vtensor<[6],f32>, !torch.list<int> -> !torch.vtensor<[2,3],f32>
      %mut = torch.aten.reshape %mutable, %s2 : !torch.tensor<[2,3],f32>, !torch.list<int> -> !torch.tensor<[2,3],f32>
      %scatter = torch.aten.slice_scatter %x, %update, %zero, %zero, %two, %one : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,3],f32>
      return %view, %mut, %scatter : !torch.vtensor<[2,3],f32>, !torch.tensor<[2,3],f32>, !torch.vtensor<[2,3],f32>
    }
    func.func @opaque_user(%x: !torch.vtensor<[4],f32>) -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>) {
      %zero = torch.constant.int 0
      %one = torch.constant.int 1
      %four = torch.constant.int 4
      %full = torch.aten.slice.Tensor %x, %zero, %zero, %four, %one : !torch.vtensor<[4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4],f32>
      %alias = torch.aten.slice.Tensor %x, %zero, %zero, %four, %one : !torch.vtensor<[4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4],f32>
      %list = torch.prim.ListConstruct %alias : (!torch.vtensor<[4],f32>) -> !torch.list<vtensor>
      torch.operator "torch.test.mutate_metadata"(%list) : (!torch.list<vtensor>) -> ()
      %fresh = torch.aten.clone %x, %zero : !torch.vtensor<[4],f32>, !torch.int -> !torch.vtensor<[4],f32>
      %shape = torch.prim.ListConstruct %four : (!torch.int) -> !torch.list<int>
      torch.operator "torch.test.mutate_shape"(%shape) : (!torch.list<int>) -> ()
      %uncertain = torch.aten.reshape %fresh, %shape : !torch.vtensor<[4],f32>, !torch.list<int> -> !torch.vtensor<[4],f32>
      %safe = torch.aten.slice.Tensor %fresh, %zero, %zero, %four, %one : !torch.vtensor<[4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4],f32>
      %uncertain_neg = torch.aten.neg %uncertain : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
      %neg = torch.aten.neg %full : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
      %safe_neg = torch.aten.neg %safe : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
      return %neg, %safe_neg, %uncertain_neg : !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>
    }
    func.func @slice_boundaries(%x: !torch.vtensor<[0],f32>) -> (!torch.vtensor<[0],f32>, !torch.vtensor<[0],f32>) {
      %minus_one = torch.constant.int -1
      %zero = torch.constant.int 0
      %one = torch.constant.int 1
      %full = torch.aten.slice.Tensor %x, %minus_one, %zero, %zero, %one : !torch.vtensor<[0],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[0],f32>
      %invalid = torch.aten.slice.Tensor %x, %one, %zero, %zero, %one : !torch.vtensor<[0],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[0],f32>
      %a = torch.aten.neg %full : !torch.vtensor<[0],f32> -> !torch.vtensor<[0],f32>
      %b = torch.aten.neg %invalid : !torch.vtensor<[0],f32> -> !torch.vtensor<[0],f32>
      return %a, %b : !torch.vtensor<[0],f32>, !torch.vtensor<[0],f32>
    }
    func.func @empty_reshape() -> (!torch.vtensor<[0],f32>, !torch.vtensor<[0,2],f32>) {
      %x = torch.vtensor.literal(dense<> : tensor<0xf32>) : !torch.vtensor<[0],f32>
      %zero = torch.constant.int 0
      %two = torch.constant.int 2
      %s0 = torch.prim.ListConstruct %zero : (!torch.int) -> !torch.list<int>
      %s1 = torch.prim.ListConstruct %zero, %two : (!torch.int, !torch.int) -> !torch.list<int>
      %id = torch.aten.reshape %x, %s0 : !torch.vtensor<[0],f32>, !torch.list<int> -> !torch.vtensor<[0],f32>
      %a = torch.aten.neg %id : !torch.vtensor<[0],f32> -> !torch.vtensor<[0],f32>
      %first = torch.aten.reshape %x, %s1 : !torch.vtensor<[0],f32>, !torch.list<int> -> !torch.vtensor<[0,2],f32>
      %second = torch.aten.reshape %first, %s1 : !torch.vtensor<[0,2],f32>, !torch.list<int> -> !torch.vtensor<[0,2],f32>
      return %a, %second : !torch.vtensor<[0],f32>, !torch.vtensor<[0,2],f32>
    }
    func.func @identity_observer(%x: !torch.vtensor<[4],f32>) -> !torch.bool {
      %zero = torch.constant.int 0
      %one = torch.constant.int 1
      %four = torch.constant.int 4
      %full = torch.aten.slice.Tensor %x, %zero, %zero, %four, %one : !torch.vtensor<[4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4],f32>
      %same = torch.aten.__is__ %x, %full : !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32> -> !torch.bool
      return %same : !torch.bool
    }
    func.func @escaping_view(%x: !torch.vtensor<[4],f32>) -> !torch.list<vtensor> {
      %zero = torch.constant.int 0
      %one = torch.constant.int 1
      %four = torch.constant.int 4
      %full = torch.aten.slice.Tensor %x, %zero, %zero, %four, %one : !torch.vtensor<[4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4],f32>
      %pair = torch.prim.ListConstruct %x, %full : (!torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>) -> !torch.list<vtensor>
      return %pair : !torch.list<vtensor>
    }
    func.func @sparse_slice(%x: !torch.vtensor<[4],f32,#sparse>) -> !torch.vtensor<[4],f32,#sparse> {
      %zero = torch.constant.int 0
      %one = torch.constant.int 1
      %four = torch.constant.int 4
      %full = torch.aten.slice.Tensor %x, %zero, %zero, %four, %one : !torch.vtensor<[4],f32,#sparse>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4],f32,#sparse>
      %neg = torch.aten.neg %full : !torch.vtensor<[4],f32,#sparse> -> !torch.vtensor<[4],f32,#sparse>
      return %neg : !torch.vtensor<[4],f32,#sparse>
    }
  )mlir",
                                            &context);
  REQUIRE(module);
  PassManager manager(&context);
  manager.addPass(kashi::createRedundantResizePass());
  REQUIRE(succeeded(manager.run(*module)));

  auto returns = [&](StringRef name) {
    auto function = module->lookupSymbol<func::FuncOp>(name);
    return function.front().getTerminator()->getOperands();
  };
  auto negInput = [](Value value) {
    auto neg = value.getDefiningOp<AtenNegOp>();
    REQUIRE(neg);
    return neg->getOperand(0);
  };
  auto shapes = returns("static_shapes");
  Value source = negInput(shapes[0]);
  REQUIRE(source.getDefiningOp<ValueTensorLiteralOp>());
  auto flat = shapes[1].getDefiningOp<AtenReshapeOp>();
  auto direct = shapes[2].getDefiningOp<AtenReshapeOp>();
  REQUIRE(flat);
  REQUIRE(direct);
  CHECK(flat->getOperand(0) == source);
  CHECK(direct->getOperand(0) == source);
  auto finalShape = direct->getOperand(1).getDefiningOp<PrimListConstructOp>();
  REQUIRE(finalShape);
  REQUIRE(finalShape->getNumOperands() == 2);
  auto rows = finalShape->getOperand(0).getDefiningOp<ConstantIntOp>();
  auto cols = finalShape->getOperand(1).getDefiningOp<ConstantIntOp>();
  REQUIRE(rows);
  REQUIRE(cols);
  CHECK(rows.getValue() == 3);
  CHECK(cols.getValue() == 2);

  auto slices = returns("slices");
  CHECK(isa<BlockArgument>(negInput(slices[0])));
  CHECK(negInput(slices[1]).getDefiningOp<AtenSliceTensorOp>());
  CHECK(negInput(slices[2]).getDefiningOp<AtenSliceTensorOp>());

  auto staticSlices = returns("static_slices");
  CHECK(isa<BlockArgument>(negInput(staticSlices[0])));
  CHECK(negInput(staticSlices[1]).getDefiningOp<AtenSliceTensorOp>());

  auto dynamicShapes = returns("dynamic_reshape");
  CHECK(negInput(dynamicShapes[0]).getDefiningOp<AtenCloneOp>());
  CHECK(negInput(dynamicShapes[1]).getDefiningOp<AtenReshapeOp>());

  auto unproven = returns("unproven");
  auto view = unproven[0].getDefiningOp<AtenViewOp>();
  REQUIRE(view);
  CHECK(view->getOperand(0).getDefiningOp<AtenReshapeOp>());
  CHECK(unproven[1].getDefiningOp<AtenReshapeOp>());
  CHECK(unproven[2].getDefiningOp<AtenSliceScatterOp>());
  CHECK(negInput(returns("opaque_user")[0]).getDefiningOp<AtenSliceTensorOp>());
  CHECK(negInput(returns("opaque_user")[1]).getDefiningOp<AtenCloneOp>());
  CHECK(negInput(returns("opaque_user")[2]).getDefiningOp<AtenReshapeOp>());
  auto boundaries = returns("slice_boundaries");
  CHECK(isa<BlockArgument>(negInput(boundaries[0])));
  CHECK(negInput(boundaries[1]).getDefiningOp<AtenSliceTensorOp>());

  auto empty = returns("empty_reshape");
  CHECK(negInput(empty[0]).getDefiningOp<ValueTensorLiteralOp>());
  auto emptyResize = empty[1].getDefiningOp<AtenReshapeOp>();
  REQUIRE(emptyResize);
  CHECK(emptyResize->getOperand(0).getDefiningOp<AtenReshapeOp>());

  auto compare = returns("identity_observer")[0].getDefiningOp<Aten__Is__Op>();
  REQUIRE(compare);
  CHECK(compare->getOperand(1).getDefiningOp<AtenSliceTensorOp>());

  auto pair = returns("escaping_view")[0].getDefiningOp<PrimListConstructOp>();
  REQUIRE(pair);
  CHECK(isa<BlockArgument>(pair->getOperand(0)));
  CHECK(pair->getOperand(1).getDefiningOp<AtenSliceTensorOp>());

  CHECK(
      negInput(returns("sparse_slice")[0]).getDefiningOp<AtenSliceTensorOp>());
}

TEST_CASE("Symbolic chain bypass requires a bound input extent",
          "[redundant-resize]") {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, TorchDialect>();
  const bool bound = GENERATE(false, true);
  const int width = GENERATE(4096, 768, 0);
  const bool valid = width == 4096;
  std::string assembly = R"mlir(
    func.func @main(%x: !torch.vtensor<[?,4096],f32>) -> (!torch.vtensor<[?,4096],f32>LIVE_TYPE) {
      %zero = torch.constant.int 0
      %base = torch.aten.clone %x, %zero : !torch.vtensor<[?,4096],f32>, !torch.int -> !torch.vtensor<[?,4096],f32>
      BINDING
      %n = torch.aten.size.int %x, %zero : !torch.vtensor<[?,4096],f32>, !torch.int -> !torch.int
      %heads = torch.constant.int 128
      %width = torch.constant.int 32
      %hidden = torch.constant.int 4096
      %bad_width = torch.constant.int BAD_WIDTH
      %infer = torch.constant.int -1
      SPLIT
      %a = torch.aten.view %base, %split : !torch.vtensor<[?,4096],f32>, !torch.list<int> -> !torch.vtensor<[?,INNER],f32>
      %merge = torch.prim.ListConstruct %infer, %hidden : (!torch.int, !torch.int) -> !torch.list<int>
      %b = torch.aten.view %a, %merge : !torch.vtensor<[?,INNER],f32>, !torch.list<int> -> !torch.vtensor<[?,4096],f32>
      return %bLIVE_VALUE : !torch.vtensor<[?,4096],f32>LIVE_TYPE
    }
  )mlir";
  assembly.replace(assembly.find("BINDING"), 7,
                   bound ? R"mlir(
                     %symbol = torch.symbolic_int "n" {min_val = 0, max_val = 9223372036854775807} : !torch.int
                     torch.bind_symbolic_shape %x, [%symbol], affine_map<()[s0] -> (s0, 4096)> : !torch.vtensor<[?,4096],f32>
                     torch.bind_symbolic_shape %base, [%symbol], affine_map<()[s0] -> (s0, 4096)> : !torch.vtensor<[?,4096],f32>
                   )mlir"
                         : "");
  auto replace = [&](const std::string &token, const std::string &replacement) {
    for (auto offset = assembly.find(token); offset != std::string::npos;
         offset = assembly.find(token, offset + replacement.size())) {
      assembly.replace(offset, token.size(), replacement);
    }
  };
  const auto badWidth = std::to_string(width);
  replace("BAD_WIDTH", badWidth);
  replace("INNER", valid ? "128,32" : badWidth);
  replace("LIVE_TYPE", valid ? ", !torch.vtensor<[?,128,32],f32>" : "");
  replace("LIVE_VALUE", valid ? ", %a" : "");
  replace("SPLIT",
          valid ? "%split = torch.prim.ListConstruct %n, %heads, %width "
                  ": (!torch.int, !torch.int, !torch.int) -> !torch.list<int>"
                : "%split = torch.prim.ListConstruct %infer, %bad_width "
                  ": (!torch.int, !torch.int) -> !torch.list<int>");
  auto module = parseSourceString<ModuleOp>(assembly, &context);
  REQUIRE(module);
  PassManager manager(&context);
  manager.addPass(kashi::createRedundantResizePass());
  REQUIRE(succeeded(manager.run(*module)));
  auto function = module->lookupSymbol<func::FuncOp>("main");
  auto *ret = function.front().getTerminator();
  auto view = ret->getOperand(0).getDefiningOp<AtenViewOp>();
  REQUIRE(view);
  CHECK(function.front().getOps<BindSymbolicShapeOp>().empty());
  if (valid) {
    auto live = ret->getOperand(1).getDefiningOp<AtenViewOp>();
    REQUIRE(live);
    CHECK(live->getOperand(0).getDefiningOp<AtenCloneOp>());
  }
  if (bound && valid) {
    CHECK(view->getOperand(0).getDefiningOp<AtenCloneOp>());
  } else {
    CHECK(view->getOperand(0).getDefiningOp<AtenViewOp>());
  }
}

TEST_CASE("Symbolic views distinguish N from twice N", "[redundant-resize]") {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, TorchDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @main(%x: !torch.vtensor<[?,8],f32>) -> (!torch.vtensor<[?,2,2],f32>, !torch.vtensor<[?,2,2],f32>) {
      %zero = torch.constant.int 0
      %infer = torch.constant.int -1
      %two = torch.constant.int 2
      %four = torch.constant.int 4
      %base = torch.aten.clone %x, %zero : !torch.vtensor<[?,8],f32>, !torch.int -> !torch.vtensor<[?,8],f32>
      %symbol = torch.symbolic_int "n" {min_val = 0, max_val = 9223372036854775807} : !torch.int
      torch.bind_symbolic_shape %base, [%symbol], affine_map<()[s0] -> (s0, 8)> : !torch.vtensor<[?,8],f32>
      %split = torch.prim.ListConstruct %infer, %four : (!torch.int, !torch.int) -> !torch.list<int>
      %a = torch.aten.view %base, %split : !torch.vtensor<[?,8],f32>, !torch.list<int> -> !torch.vtensor<[?,4],f32>
      %n = torch.aten.size.int %base, %zero : !torch.vtensor<[?,8],f32>, !torch.int -> !torch.int
      %twice = torch.aten.size.int %a, %zero : !torch.vtensor<[?,4],f32>, !torch.int -> !torch.int
      %good = torch.prim.ListConstruct %twice, %two, %two : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
      %bad = torch.prim.ListConstruct %n, %two, %two : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
      %b = torch.aten.view %a, %good : !torch.vtensor<[?,4],f32>, !torch.list<int> -> !torch.vtensor<[?,2,2],f32>
      %c = torch.aten.view %a, %bad : !torch.vtensor<[?,4],f32>, !torch.list<int> -> !torch.vtensor<[?,2,2],f32>
      return %b, %c : !torch.vtensor<[?,2,2],f32>, !torch.vtensor<[?,2,2],f32>
    }
  )mlir",
                                            &context);
  REQUIRE(module);
  PassManager manager(&context);
  manager.addPass(kashi::createRedundantResizePass());
  REQUIRE(succeeded(manager.run(*module)));
  auto function = module->lookupSymbol<func::FuncOp>("main");
  auto *ret = function.front().getTerminator();
  auto good = ret->getOperand(0).getDefiningOp<AtenViewOp>();
  auto bad = ret->getOperand(1).getDefiningOp<AtenViewOp>();
  REQUIRE(good);
  REQUIRE(bad);
  CHECK(good->getOperand(0).getDefiningOp<AtenCloneOp>());
  CHECK(bad->getOperand(0).getDefiningOp<AtenViewOp>());
}
} // namespace
