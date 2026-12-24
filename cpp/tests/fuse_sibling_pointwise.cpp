#include "../plugin/fuse_sibling_pointwise.h"

#include <iterator>
#include <string>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h" // IWYU pragma: keep
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/SetVector.h"

namespace {
using namespace mlir;

/// Parse and run the real pass in an isolated context owned by the caller.
OwningOpRef<ModuleOp> transform(MLIRContext &context, StringRef source,
                                std::uint64_t *applications = nullptr) {
  context.loadDialect<arith::ArithDialect, func::FuncDialect,
                      linalg::LinalgDialect, tensor::TensorDialect>();
  auto module = parseSourceString<ModuleOp>(source, &context);
  REQUIRE(module);
  PassManager manager(&context);
  manager.addPass(kashi::createFuseSiblingPointwisePass(applications));
  REQUIRE(succeeded(manager.run(*module)));
  return module;
}

/// Fold the scalar evaluation function and return its integer results.
SmallVector<int64_t> foldedResults(ModuleOp module, func::FuncOp evaluation) {
  PassManager manager(module.getContext());
  manager.addPass(createCanonicalizerPass());
  REQUIRE(succeeded(manager.run(module)));
  SmallVector<int64_t> values;
  auto returned = cast<func::ReturnOp>(evaluation.front().getTerminator());
  for (Value value : returned.getOperands()) {
    auto constant = value.getDefiningOp<arith::ConstantOp>();
    REQUIRE(constant);
    values.push_back(cast<IntegerAttr>(constant.getValue()).getInt());
  }
  return values;
}

/// Evaluate the static, identity-indexed integer fixtures with MLIR's scalar
/// folder. Upstream Linalg constant folding does not evaluate these arbitrary
/// multi-output regions. Substitute literal inputs/coordinates into the fused
/// body, then canonicalize the actual arithmetic and tensor.extract operations;
/// this does not reimplement either fusion or the arithmetic being tested.
SmallVector<int64_t> evaluate(ModuleOp module, linalg::GenericOp op,
                              ArrayRef<int64_t> sharedValues) {
  auto type = cast<RankedTensorType>(op.getOutputs().front().getType());
  REQUIRE(type.getRank() == 2);
  REQUIRE(type.hasStaticShape());
  REQUIRE(type.getElementType().isInteger(64));
  REQUIRE(llvm::all_of(op.getIndexingMapsArray(),
                       [](AffineMap map) { return map.isIdentity(); }));
  OpBuilder builder(module.getContext());
  auto loc = builder.getUnknownLoc();
  SmallVector<Type> resultTypes(type.getNumElements() * op->getNumResults(),
                                builder.getI64Type());
  builder.setInsertionPointToEnd(module.getBody());
  auto evaluation = func::FuncOp::create(
      builder, loc, "evaluate", builder.getFunctionType({}, resultTypes));
  builder.setInsertionPointToStart(evaluation.addEntryBlock());
  llvm::SetVector<Value> captures;
  getUsedValuesDefinedAbove(op.getRegion(), captures);
  IRMapping constants;
  for (Value capture : captures) {
    auto constant = capture.getDefiningOp<arith::ConstantOp>();
    REQUIRE(constant);
    builder.clone(*constant.getOperation(), constants);
  }
  SmallVector<Value> results;
  Block &body = op.getRegion().front();
  for (int64_t row = 0; row < type.getDimSize(0); ++row) {
    for (int64_t column = 0; column < type.getDimSize(1); ++column) {
      IRMapping mapping = constants;
      for (auto [i, input] : llvm::enumerate(op.getInputs())) {
        const auto lane = row * type.getDimSize(1) + column;
        // Supply the shared producer's output directly at the fused boundary.
        int64_t value = sharedValues[lane];
        if (auto constant = input.getDefiningOp<arith::ConstantOp>()) {
          auto values = cast<DenseIntElementsAttr>(constant.getValue())
                            .getValues<int64_t>();
          value = *std::next(values.begin(), lane);
        } else {
          REQUIRE(input.getDefiningOp<linalg::GenericOp>());
        }
        mapping.map(body.getArgument(i),
                    arith::ConstantIntOp::create(builder, loc, value, 64));
      }
      for (Operation &scalar : body.without_terminator()) {
        if (auto index = dyn_cast<linalg::IndexOp>(scalar)) {
          REQUIRE(index.getDim() < 2);
          mapping.map(index.getResult(),
                      arith::ConstantIndexOp::create(
                          builder, loc, index.getDim() == 0 ? row : column));
        } else {
          builder.clone(scalar, mapping);
        }
      }
      auto yield = cast<linalg::YieldOp>(body.getTerminator());
      for (Value value : yield.getValues()) {
        results.push_back(mapping.lookupOrDefault(value));
      }
    }
  }
  func::ReturnOp::create(builder, loc, results);
  return foldedResults(module, evaluation);
}

TEST_CASE("Sibling fusion retains both scalar recipes and result order",
          "[sibling-pointwise]") {
  // Swapping the second region's input mapping or its yield would corrupt one
  // result even though the merged operation would still verify successfully.
  constexpr auto source = R"mlir(
module {
  func.func @main(%seed: tensor<2x3xi64>) -> (tensor<2x3xi64>, tensor<2x3xi64>) {
    %y = arith.constant dense<[[10, 20, 30], [40, 50, 60]]> : tensor<2x3xi64>
    %empty = tensor.empty() : tensor<2x3xi64>
    %x = linalg.generic {
      indexing_maps = [affine_map<(t, f) -> (t, f)>, affine_map<(t, f) -> (t, f)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%seed : tensor<2x3xi64>) outs(%empty : tensor<2x3xi64>) {
    ^bb0(%in: i64, %out: i64):
      %one = arith.constant 1 : i64
      %next = arith.addi %in, %one : i64
      linalg.yield %next : i64
    } -> tensor<2x3xi64>
    %a = linalg.generic {
      indexing_maps = [affine_map<(t, f) -> (t, f)>, affine_map<(t, f) -> (t, f)>, affine_map<(t, f) -> (t, f)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%x, %y : tensor<2x3xi64>, tensor<2x3xi64>) outs(%empty : tensor<2x3xi64>) {
    ^bb0(%xv: i64, %yv: i64, %out: i64):
      %sum = arith.addi %xv, %yv : i64
      linalg.yield %sum : i64
    } -> tensor<2x3xi64>
    %b = linalg.generic {
      indexing_maps = [affine_map<(t, f) -> (t, f)>, affine_map<(t, f) -> (t, f)>, affine_map<(t, f) -> (t, f)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%y, %x : tensor<2x3xi64>, tensor<2x3xi64>) outs(%empty : tensor<2x3xi64>) {
    ^bb0(%yv: i64, %xv: i64, %out: i64):
      %difference = arith.subi %yv, %xv : i64
      linalg.yield %difference : i64
    } -> tensor<2x3xi64>
    return %a, %b : tensor<2x3xi64>, tensor<2x3xi64>
  }
}
)mlir";
  MLIRContext context;
  std::uint64_t applications = 0;
  auto module = transform(context, source, &applications);
  REQUIRE(applications == 1);
  auto function = *module->getOps<func::FuncOp>().begin();
  auto returned = cast<func::ReturnOp>(function.front().getTerminator());
  auto fused = returned.getOperand(0).getDefiningOp<linalg::GenericOp>();
  REQUIRE(fused);
  REQUIRE(returned.getOperand(1).getDefiningOp() == fused);
  REQUIRE(fused.getNumDpsInputs() == 2);
  REQUIRE(fused->getNumResults() == 2);

  // Literal, hand-computed lane-major pairs catch reversed inputs or yields.
  REQUIRE(
      evaluate(*module, fused, {0, 1, 2, 3, 4, 5}) ==
      SmallVector<int64_t>({10, 10, 21, 19, 32, 28, 43, 37, 54, 46, 65, 55}));
}

TEST_CASE("Coordinate generators inline without moving an early result user",
          "[sibling-pointwise]") {
  constexpr auto source = R"mlir(
module {
  func.func private @observe(tensor<?x3xi64>)
  func.func @main(%seed: tensor<?x3xi64>, %n: index) -> (tensor<?x3xi64>, tensor<?x3xi64>) {
    %empty = tensor.empty(%n) : tensor<?x3xi64>
    %x = linalg.generic {
      indexing_maps = [affine_map<(t, f) -> (t, f)>, affine_map<(t, f) -> (t, f)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%seed : tensor<?x3xi64>) outs(%empty : tensor<?x3xi64>) {
    ^bb0(%in: i64, %out: i64):
      %square = arith.muli %in, %in : i64
      linalg.yield %square : i64
    } -> tensor<?x3xi64>
    %a = linalg.generic {
      indexing_maps = [affine_map<(t, f) -> (t, f)>, affine_map<(t, f) -> (t, f)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%x : tensor<?x3xi64>) outs(%empty : tensor<?x3xi64>) {
    ^bb0(%in: i64, %out: i64):
      %double = arith.addi %in, %in : i64
      linalg.yield %double : i64
    } -> tensor<?x3xi64>
    func.call @observe(%a) : (tensor<?x3xi64>) -> ()
    %columns = tensor.empty() : tensor<3xi64>
    %indices = linalg.generic {
      indexing_maps = [affine_map<(f) -> (f)>], iterator_types = ["parallel"]
    } outs(%columns : tensor<3xi64>) {
    ^bb0(%out: i64):
      %f = linalg.index 0 : index
      %i = arith.index_cast %f : index to i64
      linalg.yield %i : i64
    } -> tensor<3xi64>
    %b = linalg.generic {
      indexing_maps = [affine_map<(t, f) -> (t, f)>, affine_map<(t, f) -> (f)>, affine_map<(t, f) -> (t, f)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%x, %indices : tensor<?x3xi64>, tensor<3xi64>) outs(%empty : tensor<?x3xi64>) {
    ^bb0(%in: i64, %column: i64, %out: i64):
      %sum = arith.addi %in, %column : i64
      linalg.yield %sum : i64
    } -> tensor<?x3xi64>
    return %a, %b : tensor<?x3xi64>, tensor<?x3xi64>
  }
}
)mlir";
  MLIRContext context;
  auto module = transform(context, source);
  auto function = module->lookupSymbol<func::FuncOp>("main");
  auto returned = cast<func::ReturnOp>(function.front().getTerminator());
  auto fused = returned.getOperand(1).getDefiningOp<linalg::GenericOp>();
  REQUIRE(fused);
  REQUIRE(returned.getOperand(0).getDefiningOp() == fused);
  auto observe = *function.front().getOps<func::CallOp>().begin();
  REQUIRE(fused->isBeforeInBlock(observe));
  REQUIRE(observe.getOperand(0) == returned.getOperand(0));
  REQUIRE(fused.getNumDpsInputs() == 1);
  auto indices =
      llvm::to_vector(fused.getRegion().front().getOps<linalg::IndexOp>());
  REQUIRE(indices.size() == 1);
  REQUIRE(indices.front().getDim() == 1);
}

TEST_CASE("Sibling fusion needs a private pointwise intermediate",
          "[sibling-pointwise]") {
  const std::string kind = GENERATE("argument", "third-user", "private");
  CAPTURE(kind);
  std::string source = R"mlir(
#id = affine_map<(i) -> (i)>
module {
  func.func private @observe(tensor<4xf32>)
  func.func @main()mlir";
  source += kind == "argument" ? "%x" : "%arg";
  source += R"mlir( : tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %empty = tensor.empty() : tensor<4xf32>
)mlir";
  if (kind != "argument") {
    source += R"mlir(
    %x = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
        ins(%arg : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
    ^bb0(%in: f32, %out: f32):
      %square = arith.mulf %in, %in : f32
      linalg.yield %square : f32
    } -> tensor<4xf32>
)mlir";
  }
  if (kind == "third-user") {
    source += "func.call @observe(%x) : (tensor<4xf32>) -> ()\n";
  }
  source += R"mlir(
    %a = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
        ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
    ^bb0(%in: f32, %out: f32):
      %double = arith.addf %in, %in : f32
      linalg.yield %double : f32
    } -> tensor<4xf32>
    %b = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
        ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
    ^bb0(%in: f32, %out: f32):
      %negated = arith.negf %in : f32
      linalg.yield %negated : f32
    } -> tensor<4xf32>
    return %a, %b : tensor<4xf32>, tensor<4xf32>
  }
}
)mlir";
  MLIRContext context;
  auto module = transform(context, source);
  auto fn = module->lookupSymbol<func::FuncOp>("main");
  auto *ret = fn.front().getTerminator();
  const bool fused =
      ret->getOperand(0).getDefiningOp() == ret->getOperand(1).getDefiningOp();
  REQUIRE(fused == (kind == "private"));
}

TEST_CASE("A multi-output sibling cannot grow into a three-output fusion",
          "[sibling-pointwise]") {
  const bool pairFirst = GENERATE(false, true);
  const std::string pair = R"mlir(
    %pair:2 = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]}
        ins(%x : tensor<4xf32>) outs(%e, %e : tensor<4xf32>, tensor<4xf32>) {
    ^bb0(%in: f32, %a: f32, %b: f32):
      %double = arith.addf %in, %in : f32
      %negated = arith.negf %in : f32
      linalg.yield %double, %negated : f32, f32
    } -> (tensor<4xf32>, tensor<4xf32>)
)mlir";
  const std::string single = R"mlir(
    %single = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
        ins(%x : tensor<4xf32>) outs(%e : tensor<4xf32>) {
    ^bb0(%in: f32, %out: f32):
      %square = arith.mulf %in, %in : f32
      linalg.yield %square : f32
    } -> tensor<4xf32>
)mlir";
  const std::string source = R"mlir(
#id = affine_map<(i) -> (i)>
module {
  func.func @main(%arg: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
    %e = tensor.empty() : tensor<4xf32>
    %x = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
        ins(%arg : tensor<4xf32>) outs(%e : tensor<4xf32>) {
    ^bb0(%in: f32, %out: f32):
      %square = arith.mulf %in, %in : f32
      linalg.yield %square : f32
    } -> tensor<4xf32>
)mlir" + (pairFirst ? pair + single : single + pair) +
                             R"mlir(
    return %pair#0, %pair#1, %single : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
  }
}
)mlir";
  MLIRContext context;
  auto module = transform(context, source);
  auto *ret =
      module->lookupSymbol<func::FuncOp>("main").front().getTerminator();
  REQUIRE(ret->getOperand(0).getDefiningOp() !=
          ret->getOperand(2).getDefiningOp());
}

TEST_CASE("Sibling fusion preserves independent reduction and matmul inputs",
          "[sibling-pointwise]") {
  const std::string kind =
      GENERATE("two-matmuls", "matmul-reduction", "same-matmul");
  CAPTURE(kind);
  std::string source = R"mlir(
#id = affine_map<(i,j) -> (i,j)>
module {
  func.func @main(%arg: tensor<2x2xf32>, %w: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %e = tensor.empty() : tensor<2x2xf32>
    %zero = arith.constant dense<0.0> : tensor<2x2xf32>
    %x = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
        ins(%arg : tensor<2x2xf32>) outs(%e : tensor<2x2xf32>) {
    ^bb0(%in: f32, %out: f32):
      %square = arith.mulf %in, %in : f32
      linalg.yield %square : f32
    } -> tensor<2x2xf32>
    %a = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<2x2xf32>) outs(%e : tensor<2x2xf32>) {
    ^bb0(%in: f32, %out: f32):
      %double = arith.addf %in, %in : f32
      linalg.yield %double : f32
    } -> tensor<2x2xf32>
    %b = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<2x2xf32>) outs(%e : tensor<2x2xf32>) {
    ^bb0(%in: f32, %out: f32):
      %negated = arith.negf %in : f32
      linalg.yield %negated : f32
    } -> tensor<2x2xf32>
)mlir";
  if (kind == "same-matmul") {
    source += R"mlir(
    %result = linalg.matmul ins(%a, %b : tensor<2x2xf32>, tensor<2x2xf32>)
        outs(%zero : tensor<2x2xf32>) -> tensor<2x2xf32>
)mlir";
  } else {
    source += R"mlir(
    %lhs = linalg.matmul ins(%a, %w : tensor<2x2xf32>, tensor<2x2xf32>)
        outs(%zero : tensor<2x2xf32>) -> tensor<2x2xf32>
)mlir";
    if (kind == "two-matmuls") {
      source += R"mlir(
    %result = linalg.matmul ins(%b, %w : tensor<2x2xf32>, tensor<2x2xf32>)
        outs(%lhs : tensor<2x2xf32>) -> tensor<2x2xf32>
)mlir";
    } else {
      source += R"mlir(
    %result = linalg.generic {
      indexing_maps = [affine_map<(i,j,k) -> (i,k)>, affine_map<(i,j,k) -> (i,j)>],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%b : tensor<2x2xf32>) outs(%lhs : tensor<2x2xf32>) {
    ^bb0(%in: f32, %out: f32):
      %sum = arith.addf %in, %out : f32
      linalg.yield %sum : f32
    } -> tensor<2x2xf32>
)mlir";
    }
  }
  source += "return %result : tensor<2x2xf32> } }";
  MLIRContext context;
  auto module = transform(context, source);
  auto fn = module->lookupSymbol<func::FuncOp>("main");
  auto first = *fn.front().getOps<linalg::MatmulOp>().begin();
  auto *last = fn.front().getTerminator()->getOperand(0).getDefiningOp();
  auto secondInput = last->getOperand(kind == "same-matmul" ? 1 : 0);
  const bool fused =
      first->getOperand(0).getDefiningOp() == secondInput.getDefiningOp();
  REQUIRE(fused == (kind == "same-matmul"));
}

TEST_CASE("Sibling fusion requires a proven domain and safe scalar bodies",
          "[sibling-pointwise]") {
  const std::string kind =
      GENERATE("different-shape", "different-dynamic-size", "destination-read",
               "side-effect", "late-input", "reduction");
  const bool reduction = kind == "reduction";
  const std::string firstShape = "2x3";
  const std::string secondShape = kind == "different-shape" ? "4x3" : "2x3";
  const bool dynamic = kind == "different-dynamic-size";
  const std::string aType =
      "tensor<" + (dynamic ? "?x3" : firstShape) + "xi64>";
  const std::string bType =
      reduction ? "tensor<3xi64>"
                : "tensor<" + (dynamic ? "?x3" : secondShape) + "xi64>";
  const std::string secondBody =
      kind == "destination-read" ? "%value = arith.addi %in, %out : i64\n"
      : kind == "side-effect"
          ? "%value = func.call @touch(%in) : (i64) -> i64\n"
      : kind == "late-input" ? "%value = arith.addi %in, %late_value : i64\n"
                             : "%value = arith.addi %in, %in : i64\n";
  const std::string outMap = reduction ? "(t, f) -> (f)" : "(t, f) -> (t, f)";
  const std::string source =
      "module { func.func private @touch(i64) -> i64\n"
      "func.func private @later() -> tensor<3xi64>\n"
      "func.func @main(%seed: tensor<3xi64>, %n: index, %m: index) -> (" +
      aType + ", " + bType +
      ") {\n"
      "%empty = tensor.empty() : tensor<3xi64>\n"
      "%columns = linalg.generic { indexing_maps = [affine_map<(f) -> (f)>, "
      "affine_map<(f) -> (f)>], iterator_types = [\"parallel\"] } "
      "ins(%seed : tensor<3xi64>) outs(%empty : tensor<3xi64>) {\n"
      "^bb0(%v: i64, %o: i64): %square = arith.muli %v, %v : i64\n"
      "linalg.yield %square : i64 } -> tensor<3xi64>\n"
      "%ae = tensor.empty(" +
      (dynamic ? "%n" : "") + ") : " + aType + "\n" +
      (kind == "destination-read"
           ? "%be = arith.constant dense<10> : " + bType + "\n"
           : std::string("%be = tensor.empty(") + (dynamic ? "%m" : "") +
                 ") : " + bType + "\n") +
      "%a = linalg.generic { indexing_maps = [affine_map<(t, f) -> (f)>, "
      "affine_map<(t, f) -> (t, f)>], iterator_types = [\"parallel\", "
      "\"parallel\"] } "
      "ins(%columns : tensor<3xi64>) outs(%ae : " +
      aType +
      ") {\n"
      "^bb0(%in: i64, %out: i64): %double = arith.addi %in, %in : i64\n"
      "linalg.yield %double : i64 } -> " +
      aType + "\n" +
      (kind == "late-input"
           ? "%late = func.call @later() : () -> tensor<3xi64>\n"
           : "") +
      (reduction ? "%data = arith.constant dense<0> : tensor<2x3xi64>\n" : "") +
      "%b = linalg.generic { indexing_maps = [affine_map<(t, f) -> (f)>, " +
      (kind == "late-input" ? "affine_map<(t, f) -> (f)>, " : "") +
      (reduction ? "affine_map<(t, f) -> (t, f)>, " : "") + "affine_map<" +
      outMap + ">], iterator_types = [" +
      (reduction ? "\"reduction\", \"parallel\""
                 : "\"parallel\", \"parallel\"") +
      "] } ins(%columns" + (kind == "late-input" ? ", %late" : "") +
      (reduction ? ", %data" : "") + " : tensor<3xi64>" +
      (kind == "late-input" ? ", tensor<3xi64>" : "") +
      (reduction ? ", tensor<2x3xi64>" : "") + ") outs(%be : " + bType +
      ") {\n"
      "^bb0(%in: i64, " +
      (kind == "late-input" ? "%late_value: i64, " : "") +
      (reduction ? "%data_value: i64, " : "") + "%out: i64): " + secondBody +
      "linalg.yield %value : i64 } -> " + bType +
      "\n"
      "return %a, %b : " +
      aType + ", " + bType + " } }";
  MLIRContext context;
  auto module = transform(context, source);
  auto function = module->lookupSymbol<func::FuncOp>("main");
  auto returned = cast<func::ReturnOp>(function.front().getTerminator());
  REQUIRE(returned.getOperand(0).getDefiningOp() !=
          returned.getOperand(1).getDefiningOp());
}

TEST_CASE("Fused gathers preserve negative positions and distinct columns",
          "[sibling-pointwise]") {
  constexpr auto source = R"mlir(
module {
  func.func @main(%seed: tensor<1x2xi64>) -> (tensor<1x2xi64>, tensor<1x2xi64>) {
    %cache = arith.constant dense<[[0, 1, 2, 3], [10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]]> : tensor<4x4xi64>
    %zero = arith.constant 0 : i64
    %four = arith.constant 4 : i64
    %two = arith.constant 2 : index
    %empty = tensor.empty() : tensor<1x2xi64>
    %positions = linalg.generic {
      indexing_maps = [affine_map<(t, f) -> (t, f)>, affine_map<(t, f) -> (t, f)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%seed : tensor<1x2xi64>) outs(%empty : tensor<1x2xi64>) {
    ^bb0(%in: i64, %out: i64):
      %negated = arith.subi %zero, %in : i64
      linalg.yield %negated : i64
    } -> tensor<1x2xi64>
    %a = linalg.generic {
      indexing_maps = [affine_map<(t, f) -> (t, f)>, affine_map<(t, f) -> (t, f)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%positions : tensor<1x2xi64>) outs(%empty : tensor<1x2xi64>) {
    ^bb0(%position: i64, %out: i64):
      %negative = arith.cmpi slt, %position, %zero : i64
      %wrapped = arith.addi %position, %four : i64
      %corrected = arith.select %negative, %wrapped, %position : i64
      %row = arith.index_cast %corrected : i64 to index
      %column = linalg.index 1 : index
      %value = tensor.extract %cache[%row, %column] : tensor<4x4xi64>
      linalg.yield %value : i64
    } -> tensor<1x2xi64>
    %b = linalg.generic {
      indexing_maps = [affine_map<(t, f) -> (t, f)>, affine_map<(t, f) -> (t, f)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%positions : tensor<1x2xi64>) outs(%empty : tensor<1x2xi64>) {
    ^bb0(%position: i64, %out: i64):
      %negative = arith.cmpi slt, %position, %zero : i64
      %wrapped = arith.addi %position, %four : i64
      %corrected = arith.select %negative, %wrapped, %position : i64
      %row = arith.index_cast %corrected : i64 to index
      %factor = linalg.index 1 : index
      %column = arith.addi %factor, %two : index
      %value = tensor.extract %cache[%row, %column] : tensor<4x4xi64>
      linalg.yield %value : i64
    } -> tensor<1x2xi64>
    return %a, %b : tensor<1x2xi64>, tensor<1x2xi64>
  }
}
)mlir";
  MLIRContext context;
  auto module = transform(context, source);
  auto function = module->lookupSymbol<func::FuncOp>("main");
  auto returned = cast<func::ReturnOp>(function.front().getTerminator());
  REQUIRE(returned.getOperand(0).getDefiningOp() ==
          returned.getOperand(1).getDefiningOp());
  auto fused = returned.getOperand(0).getDefiningOp<linalg::GenericOp>();
  REQUIRE(fused);
  REQUIRE(evaluate(*module, fused, {-1, 1}) ==
          SmallVector<int64_t>({30, 32, 11, 13}));
}

TEST_CASE("Dependent pointwise operations are not siblings",
          "[sibling-pointwise]") {
  const bool capture = GENERATE(false, true);
  const std::string source =
      "module { func.func @main(%seed: tensor<2x3xi64>) -> "
      "(tensor<2x3xi64>, tensor<2x3xi64>) {\n"
      "%empty = tensor.empty() : tensor<2x3xi64>\n"
      "%x = linalg.generic { indexing_maps = [affine_map<(t, f) -> (t, f)>, "
      "affine_map<(t, f) -> (t, f)>], iterator_types = [\"parallel\", "
      "\"parallel\"] } ins(%seed : tensor<2x3xi64>) outs(%empty : "
      "tensor<2x3xi64>) {\n"
      "^bb0(%v: i64, %o: i64): %square = arith.muli %v, %v : i64\n"
      "linalg.yield %square : i64 } -> tensor<2x3xi64>\n"
      "%a = linalg.generic { indexing_maps = [affine_map<(t, f) -> (t, f)>, "
      "affine_map<(t, f) -> (t, f)>], iterator_types = [\"parallel\", "
      "\"parallel\"] } "
      "ins(%x : tensor<2x3xi64>) outs(%empty : tensor<2x3xi64>) {\n"
      "^bb0(%in: i64, %out: i64): %twice = arith.addi %in, %in : i64\n"
      "linalg.yield %twice : i64 } -> tensor<2x3xi64>\n"
      "%b = linalg.generic { indexing_maps = [affine_map<(t, f) -> (t, f)>, " +
      std::string(capture ? "" : "affine_map<(t, f) -> (t, f)>, ") +
      "affine_map<(t, f) -> (t, f)>], iterator_types = [\"parallel\", "
      "\"parallel\"] } "
      "ins(%x" +
      (capture ? "" : ", %a") + " : tensor<2x3xi64>" +
      (capture ? "" : ", tensor<2x3xi64>") +
      ") outs(%empty : tensor<2x3xi64>) {\n^bb0(%in: i64, " +
      (capture ? "" : "%dependent: i64, ") + "%out: i64):\n" +
      (capture ? "%t = linalg.index 0 : index\n"
                 "%f = linalg.index 1 : index\n"
                 "%dependent = tensor.extract %a[%t, %f] : tensor<2x3xi64>\n"
               : "") +
      "%sum = arith.addi %in, %dependent : i64\n"
      "linalg.yield %sum : i64 } -> tensor<2x3xi64>\n"
      "return %a, %b : tensor<2x3xi64>, tensor<2x3xi64> } }";
  MLIRContext context;
  auto module = transform(context, source);
  auto function = module->lookupSymbol<func::FuncOp>("main");
  auto returned = cast<func::ReturnOp>(function.front().getTerminator());
  auto first = returned.getOperand(0).getDefiningOp<linalg::GenericOp>();
  auto second = returned.getOperand(1).getDefiningOp<linalg::GenericOp>();
  REQUIRE(first);
  REQUIRE(second);
  REQUIRE(first != second);
  if (capture) {
    auto extract =
        *second.getRegion().front().getOps<tensor::ExtractOp>().begin();
    REQUIRE(extract.getTensor() == returned.getOperand(0));
  } else {
    REQUIRE(second.getInputs()[1] == returned.getOperand(0));
  }
}
} // namespace
