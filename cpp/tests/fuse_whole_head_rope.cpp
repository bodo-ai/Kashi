#include "../plugin/fuse_whole_head_rope.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstdint>
#include <string>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h" // IWYU pragma: keep
#include "mlir/Pass/PassManager.h"

namespace {
using namespace mlir;

// Before: normalize, gather partner/factors, rotate, select normalized tail.
// After: share row sums and normalize/rotate in one channel-parallel generic.
std::string fixture(int factors) {
  std::string assembly = R"mlir(
module {
  func.func @main(%raw: tensor<2x16xbf16>, %gain: tensor<16xf32>, %partner_idx: tensor<16xi64>, %factor_idx: tensor<16xi64>, %active: tensor<16xi1>, %first: tensor<16xi1>, %cos: tensor<FACTORSxbf16>, %sin: tensor<FACTORSxbf16>) -> tensor<2x16xbf16> {
    %zero = arith.constant 0.0 : f32
    %width = arith.constant 16.0 : f32
    %eps = arith.constant 1.0e-6 : f32
    %wide_dst = tensor.empty() : tensor<2x16xf32>
    %row_dst = tensor.empty() : tensor<2xf32>
    %head_dst = tensor.empty() : tensor<2x16xbf16>
    %wide = linalg.generic {indexing_maps = [affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(t,c)>], iterator_types = ["parallel", "parallel"]} ins(%raw : tensor<2x16xbf16>) outs(%wide_dst : tensor<2x16xf32>) {
    ^bb0(%x: bf16, %dst: f32):
      %v = arith.extf %x : bf16 to f32
      linalg.yield %v : f32
    } -> tensor<2x16xf32>
    %squares = linalg.generic {indexing_maps = [affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(t,c)>], iterator_types = ["parallel", "parallel"]} ins(%wide, %wide : tensor<2x16xf32>, tensor<2x16xf32>) outs(%wide_dst : tensor<2x16xf32>) {
    ^bb0(%x: f32, %y: f32, %dst: f32):
      %v = arith.mulf %x, %y : f32
      linalg.yield %v : f32
    } -> tensor<2x16xf32>
    %zeros = linalg.fill ins(%zero : f32) outs(%row_dst : tensor<2xf32>) -> tensor<2xf32>
    %sum = linalg.generic {indexing_maps = [affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(t)>], iterator_types = ["parallel", "reduction"]} ins(%squares : tensor<2x16xf32>) outs(%zeros : tensor<2xf32>) {
    ^bb0(%x: f32, %acc: f32):
      %v = arith.addf %x, %acc : f32
      linalg.yield %v : f32
    } -> tensor<2xf32>
    %means = linalg.generic {indexing_maps = [affine_map<(t)->(t)>, affine_map<(t)->(t)>], iterator_types = ["parallel"]} ins(%sum : tensor<2xf32>) outs(%row_dst : tensor<2xf32>) {
    ^bb0(%x: f32, %dst: f32):
      %v = arith.divf %x, %width : f32
      linalg.yield %v : f32
    } -> tensor<2xf32>
    %variances = linalg.generic {indexing_maps = [affine_map<(t)->(t)>, affine_map<(t)->(t)>], iterator_types = ["parallel"]} ins(%means : tensor<2xf32>) outs(%row_dst : tensor<2xf32>) {
    ^bb0(%x: f32, %dst: f32):
      %v = arith.addf %x, %eps : f32
      linalg.yield %v : f32
    } -> tensor<2xf32>
    %inverse = linalg.generic {indexing_maps = [affine_map<(t)->(t)>, affine_map<(t)->(t)>], iterator_types = ["parallel"]} ins(%variances : tensor<2xf32>) outs(%row_dst : tensor<2xf32>) {
    ^bb0(%x: f32, %dst: f32):
      %v = math.rsqrt %x : f32
      linalg.yield %v : f32
    } -> tensor<2xf32>
    %scaled = linalg.generic {indexing_maps = [affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(t)>, affine_map<(t,c)->(t,c)>], iterator_types = ["parallel", "parallel"]} ins(%wide, %inverse : tensor<2x16xf32>, tensor<2xf32>) outs(%wide_dst : tensor<2x16xf32>) {
    ^bb0(%x: f32, %inv: f32, %dst: f32):
      %v = arith.mulf %x, %inv : f32
      linalg.yield %v : f32
    } -> tensor<2x16xf32>
    %weighted = linalg.generic {indexing_maps = [affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(c)>, affine_map<(t,c)->(t,c)>], iterator_types = ["parallel", "parallel"]} ins(%scaled, %gain : tensor<2x16xf32>, tensor<16xf32>) outs(%wide_dst : tensor<2x16xf32>) {
    ^bb0(%x: f32, %w: f32, %dst: f32):
      %v = arith.mulf %x, %w : f32
      linalg.yield %v : f32
    } -> tensor<2x16xf32>
    %norm = linalg.generic {indexing_maps = [affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(t,c)>], iterator_types = ["parallel", "parallel"]} ins(%weighted : tensor<2x16xf32>) outs(%head_dst : tensor<2x16xbf16>) {
    ^bb0(%x: f32, %dst: bf16):
      %v = arith.truncf %x : f32 to bf16
      linalg.yield %v : bf16
    } -> tensor<2x16xbf16>
    %partner = linalg.generic {indexing_maps = [affine_map<(t,c)->(c)>, affine_map<(t,c)->(t,c)>], iterator_types = ["parallel", "parallel"]} ins(%partner_idx : tensor<16xi64>) outs(%head_dst : tensor<2x16xbf16>) {
    ^bb0(%pi: i64, %dst: bf16):
      %t = linalg.index 0 : index
      %p = arith.index_cast %pi : i64 to index
      %v = tensor.extract %norm[%t, %p] : tensor<2x16xbf16>
      linalg.yield %v : bf16
    } -> tensor<2x16xbf16>
    %factor_dst = tensor.empty() : tensor<16xbf16>
    %cos_full = linalg.generic {indexing_maps = [affine_map<(c)->(c)>, affine_map<(c)->(c)>], iterator_types = ["parallel"]} ins(%factor_idx : tensor<16xi64>) outs(%factor_dst : tensor<16xbf16>) {
    ^bb0(%fi: i64, %dst: bf16):
      %f = arith.index_cast %fi : i64 to index
      %v = tensor.extract %cos[%f] : tensor<FACTORSxbf16>
      linalg.yield %v : bf16
    } -> tensor<16xbf16>
    %sin_full = linalg.generic {indexing_maps = [affine_map<(c)->(c)>, affine_map<(c)->(c)>], iterator_types = ["parallel"]} ins(%factor_idx : tensor<16xi64>) outs(%factor_dst : tensor<16xbf16>) {
    ^bb0(%fi: i64, %dst: bf16):
      %f = arith.index_cast %fi : i64 to index
      %v = tensor.extract %sin[%f] : tensor<FACTORSxbf16>
      linalg.yield %v : bf16
    } -> tensor<16xbf16>
    %direct = linalg.generic {indexing_maps = [affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(c)>, affine_map<(t,c)->(t,c)>], iterator_types = ["parallel", "parallel"]} ins(%norm, %cos_full : tensor<2x16xbf16>, tensor<16xbf16>) outs(%head_dst : tensor<2x16xbf16>) {
    ^bb0(%x: bf16, %factor: bf16, %dst: bf16):
      %v = arith.mulf %x, %factor : bf16
      linalg.yield %v : bf16
    } -> tensor<2x16xbf16>
    %cross = linalg.generic {indexing_maps = [affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(c)>, affine_map<(t,c)->(t,c)>], iterator_types = ["parallel", "parallel"]} ins(%partner, %sin_full : tensor<2x16xbf16>, tensor<16xbf16>) outs(%head_dst : tensor<2x16xbf16>) {
    ^bb0(%x: bf16, %factor: bf16, %dst: bf16):
      %v = arith.mulf %x, %factor : bf16
      linalg.yield %v : bf16
    } -> tensor<2x16xbf16>
    %negative = linalg.generic {indexing_maps = [affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(t,c)>], iterator_types = ["parallel", "parallel"]} ins(%cross : tensor<2x16xbf16>) outs(%head_dst : tensor<2x16xbf16>) {
    ^bb0(%x: bf16, %dst: bf16):
      %v = arith.negf %x : bf16
      linalg.yield %v : bf16
    } -> tensor<2x16xbf16>
    %signed = linalg.generic {indexing_maps = [affine_map<(t,c)->(c)>, affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(t,c)>], iterator_types = ["parallel", "parallel"]} ins(%first, %negative, %cross : tensor<16xi1>, tensor<2x16xbf16>, tensor<2x16xbf16>) outs(%head_dst : tensor<2x16xbf16>) {
    ^bb0(%first_lane: i1, %neg: bf16, %pos: bf16, %dst: bf16):
      %v = arith.select %first_lane, %neg, %pos : bf16
      linalg.yield %v : bf16
    } -> tensor<2x16xbf16>
    %rotated = linalg.generic {indexing_maps = [affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(t,c)>], iterator_types = ["parallel", "parallel"]} ins(%direct, %signed : tensor<2x16xbf16>, tensor<2x16xbf16>) outs(%head_dst : tensor<2x16xbf16>) {
    ^bb0(%x: bf16, %y: bf16, %dst: bf16):
      %v = arith.addf %x, %y : bf16
      linalg.yield %v : bf16
    } -> tensor<2x16xbf16>
    %out = linalg.generic {indexing_maps = [affine_map<(t,c)->(c)>, affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(t,c)>, affine_map<(t,c)->(t,c)>], iterator_types = ["parallel", "parallel"]} ins(%active, %rotated, %norm : tensor<16xi1>, tensor<2x16xbf16>, tensor<2x16xbf16>) outs(%head_dst : tensor<2x16xbf16>) {
    ^bb0(%active_lane: i1, %rot: bf16, %tail: bf16, %dst: bf16):
      %v = arith.select %active_lane, %rot, %tail : bf16
      linalg.yield %v : bf16
    } -> tensor<2x16xbf16>
    return %out : tensor<2x16xbf16>
  }
}
)mlir";
  std::string size = factors < 0 ? "?" : std::to_string(factors);
  for (auto offset = assembly.find("FACTORS"); offset != std::string::npos;
       offset = assembly.find("FACTORS", offset)) {
    assembly.replace(offset, 7, size);
  }
  return assembly;
}

TEST_CASE(
    "Whole-head RoPE protects masked indices without scalar channel control",
    "[whole-head-rope]") {
  MLIRContext context;
  context.loadDialect<arith::ArithDialect, func::FuncDialect,
                      linalg::LinalgDialect, math::MathDialect, scf::SCFDialect,
                      tensor::TensorDialect>();
  int factors = GENERATE(0, 4, -1);
  CAPTURE(factors);
  auto module = parseSourceString<ModuleOp>(fixture(factors), &context);
  REQUIRE(module);
  std::uint64_t applications = 0;
  PassManager manager(&context);
  manager.addPass(kashi::createFuseWholeHeadRopePass(&applications));
  REQUIRE(succeeded(manager.run(*module)));
  REQUIRE(applications == 1);
  auto function = module->lookupSymbol<func::FuncOp>("main");
  auto result = function.front().getTerminator()->getOperand(0);
  auto epilogue = result.getDefiningOp<linalg::GenericOp>();
  REQUIRE(epilogue);
  auto mask = epilogue.getRegion().front().getArgument(6);
  epilogue.walk([&](tensor::ExtractOp extract) {
    if (factors > 0) {
      CHECK_FALSE(extract->getParentOfType<scf::IfOp>());
      auto index =
          extract.getIndices().back().getDefiningOp<arith::IndexCastOp>();
      REQUIRE(index);
      auto safe = index.getIn().getDefiningOp<arith::SelectOp>();
      REQUIRE(safe);
      CHECK(safe.getCondition() == mask);
      APInt zero;
      CHECK(matchPattern(safe.getFalseValue(), m_ConstantInt(&zero)));
      CHECK(zero.isZero());
      CHECK(safe.getTrueValue() ==
            epilogue.getRegion().front().getArgument(
                extract.getTensor() == function.getArgument(6) ||
                        extract.getTensor() == function.getArgument(7)
                    ? 5
                    : 4));
    } else {
      // Zero is not a valid substitute in an empty factor row. The original
      // conditional must keep every partner/factor read inside its true arm.
      auto guarded = extract->getParentOfType<scf::IfOp>();
      REQUIRE(guarded);
      CHECK(guarded.getCondition() == mask);
      CHECK(extract->getParentRegion() == &guarded.getThenRegion());
    }
  });
  auto yield =
      cast<linalg::YieldOp>(epilogue.getRegion().front().getTerminator());
  if (factors > 0) {
    auto tail = yield.getOperand(0).getDefiningOp<arith::SelectOp>();
    REQUIRE(tail);
    CHECK(tail.getCondition() == mask);
    CHECK(tail.getFalseValue().getDefiningOp<arith::TruncFOp>());
  } else {
    CHECK(yield.getOperand(0).getDefiningOp<scf::IfOp>());
  }
}
} // namespace
