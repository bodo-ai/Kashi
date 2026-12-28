#include "../plugin/fuse_sibling_epilogue.h"

#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <string>

#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtDialect.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h" // IWYU pragma: keep
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h" // IWYU pragma: keep
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

namespace {
using namespace mlir;

using namespace mlir::iree_compiler;

constexpr llvm::StringLiteral kMotivating = R"mlir(
  #id = affine_map<(d0, d1) -> (d0, d1)>
  #row = affine_map<(d0, d1) -> (d0)>
  #v = affine_map<(d0) -> (d0)>
  func.func @f(%x: tensor<?x5120xbf16>, %r: tensor<?x5120xbf16>) -> (tensor<?x5120xbf16>, tensor<?x5120xbf16>) {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.0 : f32
    %n = tensor.dim %x, %c0 : tensor<?x5120xbf16>
    %e32 = tensor.empty(%n) : tensor<?x5120xf32>
    %e16 = tensor.empty(%n) : tensor<?x5120xbf16>
    %erow = tensor.empty(%n) : tensor<?xf32>
    %s = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]} ins(%x, %r : tensor<?x5120xbf16>, tensor<?x5120xbf16>) outs(%e32 : tensor<?x5120xf32>) {
    ^bb0(%a: bf16, %b: bf16, %o: f32):
      %fa = arith.extf %a : bf16 to f32
      %fb = arith.extf %b : bf16 to f32
      %sum = arith.addf %fa, %fb : f32
      linalg.yield %sum : f32
    } -> tensor<?x5120xf32>
    %resid = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%s : tensor<?x5120xf32>) outs(%e16 : tensor<?x5120xbf16>) {
    ^bb0(%a: f32, %o: bf16):
      %t = arith.truncf %a : f32 to bf16
      linalg.yield %t : bf16
    } -> tensor<?x5120xbf16>
    %fill = linalg.fill ins(%zero : f32) outs(%erow : tensor<?xf32>) -> tensor<?xf32>
    %ss = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]} ins(%s : tensor<?x5120xf32>) outs(%fill : tensor<?xf32>) {
    ^bb0(%a: f32, %acc: f32):
      %sq = arith.mulf %a, %a : f32
      %add = arith.addf %sq, %acc : f32
      linalg.yield %add : f32
    } -> tensor<?xf32>
    %inv = linalg.generic {indexing_maps = [#v, #v], iterator_types = ["parallel"]} ins(%ss : tensor<?xf32>) outs(%erow : tensor<?xf32>) {
    ^bb0(%a: f32, %o: f32):
      %q = math.rsqrt %a : f32
      linalg.yield %q : f32
    } -> tensor<?xf32>
    %scaled = linalg.generic {indexing_maps = [#id, #row, #id], iterator_types = ["parallel", "parallel"]} ins(%s, %inv : tensor<?x5120xf32>, tensor<?xf32>) outs(%e32 : tensor<?x5120xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %m = arith.mulf %a, %b : f32
      linalg.yield %m : f32
    } -> tensor<?x5120xf32>
    %normed = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%scaled : tensor<?x5120xf32>) outs(%e16 : tensor<?x5120xbf16>) {
    ^bb0(%a: f32, %o: bf16):
      %t = arith.truncf %a : f32 to bf16
      linalg.yield %t : bf16
    } -> tensor<?x5120xbf16>
    return %resid, %normed : tensor<?x5120xbf16>, tensor<?x5120xbf16>
  }
)mlir";

OwningOpRef<ModuleOp> parse(MLIRContext &context, StringRef ir) {
  context.loadDialect<arith::ArithDialect, func::FuncDialect,
                      linalg::LinalgDialect, math::MathDialect,
                      tensor::TensorDialect, IREE::Flow::FlowDialect,
                      IREE::TensorExt::IREETensorExtDialect>();
  auto module = parseSourceString<ModuleOp>(ir, &context);
  REQUIRE(module);
  return module;
}

OwningOpRef<ModuleOp> runPass(MLIRContext &context, StringRef ir,
                              std::uint64_t *applications = nullptr) {
  auto module = parse(context, ir);
  PassManager manager(&context);
  manager.addPass(kashi::createFuseSiblingEpiloguePass(applications));
  REQUIRE(succeeded(manager.run(*module)));
  return module;
}

std::string print(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream);
  return text;
}

bool unchanged(MLIRContext &context, StringRef ir) {
  return print(*parse(context, ir)) == print(*runPass(context, ir));
}

void replaceOnce(std::string &text, const std::string &from,
                 const std::string &to) {
  auto offset = text.find(from);
  REQUIRE(offset != std::string::npos);
  text.replace(offset, from.size(), to);
}

std::string withEarlyUse(std::string ir, const std::string &value) {
  replaceOnce(
      ir, "    %scaled = ",
      "    %use = linalg.generic {indexing_maps = [#id, #id], "
      "iterator_types = [\"parallel\", \"parallel\"]} ins(" +
          value +
          R"mlir( : tensor<?x5120xbf16>) outs(%e16 : tensor<?x5120xbf16>) {
    ^bb0(%a: bf16, %o: bf16):
      %t = arith.negf %a : bf16
      linalg.yield %t : bf16
    } -> tensor<?x5120xbf16>
    %scaled = )mlir");
  replaceOnce(ir, "return " + value + ",", "return %use,");
  return ir;
}

std::string withBarriers(std::string ir) {
  replaceOnce(ir, "    %fill = ", R"mlir(
    %rb = iree_tensor_ext.compute_barrier.end %resid : tensor<?x5120xbf16>{%n} -> tensor<?x5120xbf16>
    %fill = )mlir");
  replaceOnce(ir, "    return %resid, %normed", R"mlir(
    %nb = iree_tensor_ext.compute_barrier.end %normed : tensor<?x5120xbf16>{%n} -> tensor<?x5120xbf16>
    return %rb, %nb)mlir");
  return ir;
}

std::string insideDispatch(std::string ir) {
  replaceOnce(ir, "    %s = ", R"mlir(
    %dispatch:2 = flow.dispatch.region -> (tensor<?x5120xbf16>{%n}, tensor<?x5120xbf16>{%n}) {
    %s = )mlir");
  replaceOnce(ir, "    return %resid, %normed", R"mlir(
    flow.return %resid, %normed : tensor<?x5120xbf16>, tensor<?x5120xbf16>
    }
    return %dispatch#0, %dispatch#1)mlir");
  return ir;
}

std::string withExtraSiblings(std::string ir, int count) {
  std::string arguments;
  std::string siblings;
  std::string results;
  std::string types;
  for (int index = 0; index < count; ++index) {
    const std::string suffix = std::to_string(index);
    arguments += ", %y" + suffix + ": tensor<?x5120xf32>";
    siblings +=
        "    %extra" + suffix +
        " = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = "
        "[\"parallel\", \"parallel\"]} ins(%s, %y" +
        suffix +
        R"mlir( : tensor<?x5120xf32>, tensor<?x5120xf32>) outs(%e32 : tensor<?x5120xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %t = arith.addf %a, %b : f32
      linalg.yield %t : f32
    } -> tensor<?x5120xf32>
)mlir";
    results += ", %extra" + suffix;
    types += ", tensor<?x5120xf32>";
  }
  replaceOnce(ir, "%r: tensor<?x5120xbf16>) -> (tensor<?x5120xbf16>",
              "%r: tensor<?x5120xbf16>" + arguments +
                  ") -> (tensor<?x5120xbf16>" + types);
  replaceOnce(ir, "    %fill = ", siblings + "    %fill = ");
  replaceOnce(ir, "return %resid, %normed : tensor<?x5120xbf16>",
              "return %resid" + results + ", %normed : tensor<?x5120xbf16>" +
                  types);
  return ir;
}

void replaceAll(std::string &text, const std::string &from,
                const std::string &to) {
  REQUIRE(text.find(from) != std::string::npos);
  for (auto offset = text.find(from); offset != std::string::npos;
       offset = text.find(from, offset + to.size())) {
    text.replace(offset, from.size(), to);
  }
}

std::string takeGeneric(std::string &ir, const std::string &name) {
  const auto start = ir.find("    " + name + " = linalg.generic");
  REQUIRE(start != std::string::npos);
  const auto bodyEnd = ir.find("\n    } -> ", start);
  REQUIRE(bodyEnd != std::string::npos);
  const auto end = ir.find('\n', bodyEnd + 1) + 1;
  std::string generic = ir.substr(start, end - start);
  ir.erase(start, end - start);
  return generic;
}

linalg::GenericOp checkMerged(ModuleOp module, unsigned siblings = 1) {
  auto function = module.lookupSymbol<func::FuncOp>("f");
  auto generics = llvm::to_vector(function.getOps<linalg::GenericOp>());
  REQUIRE(generics.size() == 5);
  auto merged = generics[4];
  REQUIRE(merged->getNumResults() == siblings + 1);
  CHECK(llvm::is_contained(merged.getInputs(), generics[0].getResult(0)));
  CHECK(llvm::is_contained(merged.getInputs(), generics[3].getResult(0)));
  auto *ret = function.front().getTerminator();
  for (unsigned index = 0; index < siblings; ++index) {
    CHECK(ret->getOperand(index) == merged.getResult(index + 1));
  }
  CHECK(ret->getOperand(siblings) == merged.getResult(0));
  return merged;
}

template <typename Op>
Op yieldedBy(linalg::GenericOp generic, unsigned result) {
  auto op = generic.getBody()
                ->getTerminator()
                ->getOperand(result)
                .template getDefiningOp<Op>();
  REQUIRE(op);
  return op;
}

Value inputRead(linalg::GenericOp generic, Value scalar) {
  auto argument = dyn_cast<BlockArgument>(scalar);
  REQUIRE(argument);
  REQUIRE(argument.getOwner() == generic.getBody());
  return generic->getOperand(argument.getArgNumber());
}

TEST_CASE("Sibling counts accumulate only successful rewrites",
          "[fuse-sibling-epilogue][optimization-counts]") {
  MLIRContext context;
  std::uint64_t applications = 7;
  SECTION("one sibling is counted once, including repeated pass execution") {
    auto module = runPass(context, kMotivating, &applications);
    checkMerged(*module);
    CHECK(applications == 8);
    auto before = print(*module);
    PassManager manager(&context);
    manager.addPass(kashi::createFuseSiblingEpiloguePass(&applications));
    REQUIRE(succeeded(manager.run(*module)));
    CHECK(applications == 8);
    CHECK(print(*module) == before);
  }
  SECTION("multiple siblings count as separate applications") {
    auto module = runPass(context, withExtraSiblings(kMotivating.str(), 1),
                          &applications);
    checkMerged(*module, 2);
    CHECK(applications == 9);
  }
  SECTION("an unsafe sibling does not increment the counter") {
    auto ir = withEarlyUse(kMotivating.str(), "%resid");
    auto module = runPass(context, ir, &applications);
    CHECK(applications == 7);
    CHECK(print(*module) == print(*parse(context, ir)));
  }
}

TEST_CASE("Sibling cast merges into the RMSNorm epilogue",
          "[fuse-sibling-epilogue]") {
  MLIRContext context;
  auto module = runPass(context, kMotivating);
  auto function = module->lookupSymbol<func::FuncOp>("f");
  auto generics = llvm::to_vector(function.getOps<linalg::GenericOp>());
  REQUIRE(generics.size() == 5);
  Value shared = generics[0].getResult(0);
  Value scaled = generics[3].getResult(0);
  auto merged = generics[4];
  REQUIRE(merged->getNumResults() == 2);

  auto *ret = function.front().getTerminator();
  CHECK(ret->getOperand(0) == merged.getResult(1));
  CHECK(ret->getOperand(1) == merged.getResult(0));

  auto *body = merged.getBody();
  CHECK(llvm::range_size(body->getOps<arith::TruncFOp>()) == 2);
  auto truncatedInput = [&](unsigned result) {
    auto trunc = body->getTerminator()
                     ->getOperand(result)
                     .getDefiningOp<arith::TruncFOp>();
    REQUIRE(trunc);
    auto argument = dyn_cast<BlockArgument>(trunc.getIn());
    REQUIRE(argument);
    return merged->getOperand(argument.getArgNumber());
  };
  CHECK(truncatedInput(0) == scaled);
  CHECK(truncatedInput(1) == shared);
}

TEST_CASE("Sibling used before the tail stays separate",
          "[fuse-sibling-epilogue]") {
  MLIRContext context;
  CHECK(unchanged(context, withEarlyUse(kMotivating.str(), "%resid")));
}

TEST_CASE("Sibling merges into the last epilogue of a LayerNorm",
          "[fuse-sibling-epilogue]") {
  MLIRContext context;
  auto module = runPass(context, R"mlir(
  #id = affine_map<(d0, d1) -> (d0, d1)>
  #row = affine_map<(d0, d1) -> (d0)>
  func.func @f(%x: tensor<?x5120xbf16>) -> (tensor<?x5120xbf16>, tensor<?x5120xf32>) {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.0 : f32
    %scale = arith.constant 1.953125e-04 : f32
    %n = tensor.dim %x, %c0 : tensor<?x5120xbf16>
    %e32 = tensor.empty(%n) : tensor<?x5120xf32>
    %e16 = tensor.empty(%n) : tensor<?x5120xbf16>
    %erow = tensor.empty(%n) : tensor<?xf32>
    %s = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<?x5120xbf16>) outs(%e32 : tensor<?x5120xf32>) {
    ^bb0(%a: bf16, %o: f32):
      %e = arith.extf %a : bf16 to f32
      linalg.yield %e : f32
    } -> tensor<?x5120xf32>
    %resid = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%s : tensor<?x5120xf32>) outs(%e16 : tensor<?x5120xbf16>) {
    ^bb0(%a: f32, %o: bf16):
      %t = arith.truncf %a : f32 to bf16
      linalg.yield %t : bf16
    } -> tensor<?x5120xbf16>
    %fill = linalg.fill ins(%zero : f32) outs(%erow : tensor<?xf32>) -> tensor<?xf32>
    %mean = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]} ins(%s : tensor<?x5120xf32>) outs(%fill : tensor<?xf32>) {
    ^bb0(%a: f32, %acc: f32):
      %m = arith.mulf %a, %scale : f32
      %add = arith.addf %m, %acc : f32
      linalg.yield %add : f32
    } -> tensor<?xf32>
    %cent = linalg.generic {indexing_maps = [#id, #row, #id], iterator_types = ["parallel", "parallel"]} ins(%s, %mean : tensor<?x5120xf32>, tensor<?xf32>) outs(%e32 : tensor<?x5120xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %d = arith.subf %a, %b : f32
      linalg.yield %d : f32
    } -> tensor<?x5120xf32>
    %var = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]} ins(%cent : tensor<?x5120xf32>) outs(%fill : tensor<?xf32>) {
    ^bb0(%a: f32, %acc: f32):
      %sq = arith.mulf %a, %a : f32
      %m = arith.mulf %sq, %scale : f32
      %add = arith.addf %m, %acc : f32
      linalg.yield %add : f32
    } -> tensor<?xf32>
    %out = linalg.generic {indexing_maps = [#id, #row, #id], iterator_types = ["parallel", "parallel"]} ins(%cent, %var : tensor<?x5120xf32>, tensor<?xf32>) outs(%e32 : tensor<?x5120xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %q = math.rsqrt %b : f32
      %m = arith.mulf %a, %q : f32
      linalg.yield %m : f32
    } -> tensor<?x5120xf32>
    return %resid, %out : tensor<?x5120xbf16>, tensor<?x5120xf32>
  }
)mlir");
  auto function = module->lookupSymbol<func::FuncOp>("f");
  auto generics = llvm::to_vector(function.getOps<linalg::GenericOp>());
  REQUIRE(generics.size() == 5);
  auto centered = generics[2];
  auto merged = generics[4];
  CHECK(centered->getNumResults() == 1);
  REQUIRE(merged->getNumResults() == 2);
  auto *ret = function.front().getTerminator();
  CHECK(ret->getOperand(0) == merged.getResult(1));
  CHECK(ret->getOperand(1) == merged.getResult(0));
}

TEST_CASE("Sibling shaped like a matmul input stays separate",
          "[fuse-sibling-epilogue]") {
  MLIRContext context;
  CHECK(unchanged(context, R"mlir(
  #id = affine_map<(d0, d1) -> (d0, d1)>
  #lhs = affine_map<(d0, d1, d2) -> (d0, d2)>
  #rhs = affine_map<(d0, d1, d2) -> (d2, d1)>
  #product = affine_map<(d0, d1, d2) -> (d0, d1)>
  func.func @f(%x: tensor<?x?xbf16>, %b: tensor<?x?xf32>) -> (tensor<?x?xbf16>, tensor<?x?xbf16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zero = arith.constant 0.0 : f32
    %n = tensor.dim %x, %c0 : tensor<?x?xbf16>
    %k = tensor.dim %x, %c1 : tensor<?x?xbf16>
    %m = tensor.dim %b, %c1 : tensor<?x?xf32>
    %ea = tensor.empty(%n, %k) : tensor<?x?xf32>
    %esib = tensor.empty(%n, %k) : tensor<?x?xbf16>
    %eroot = tensor.empty(%n, %m) : tensor<?x?xf32>
    %etail = tensor.empty(%n, %m) : tensor<?x?xbf16>
    %a = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<?x?xbf16>) outs(%ea : tensor<?x?xf32>) {
    ^bb0(%in: bf16, %o: f32):
      %e = arith.extf %in : bf16 to f32
      linalg.yield %e : f32
    } -> tensor<?x?xf32>
    %sib = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%a : tensor<?x?xf32>) outs(%esib : tensor<?x?xbf16>) {
    ^bb0(%in: f32, %o: bf16):
      %t = arith.truncf %in : f32 to bf16
      linalg.yield %t : bf16
    } -> tensor<?x?xbf16>
    %fill = linalg.fill ins(%zero : f32) outs(%eroot : tensor<?x?xf32>) -> tensor<?x?xf32>
    %root = linalg.generic {indexing_maps = [#lhs, #rhs, #product], iterator_types = ["parallel", "parallel", "reduction"]} ins(%a, %b : tensor<?x?xf32>, tensor<?x?xf32>) outs(%fill : tensor<?x?xf32>) {
    ^bb0(%l: f32, %r: f32, %acc: f32):
      %p = arith.mulf %l, %r : f32
      %add = arith.addf %p, %acc : f32
      linalg.yield %add : f32
    } -> tensor<?x?xf32>
    %tail = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%root : tensor<?x?xf32>) outs(%etail : tensor<?x?xbf16>) {
    ^bb0(%in: f32, %o: bf16):
      %t = arith.truncf %in : f32 to bf16
      linalg.yield %t : bf16
    } -> tensor<?x?xbf16>
    return %sib, %tail : tensor<?x?xbf16>, tensor<?x?xbf16>
  }
)mlir"));
}

TEST_CASE("Sibling compute barrier moves below the merged epilogue",
          "[fuse-sibling-epilogue]") {
  MLIRContext context;
  auto module = runPass(context, withBarriers(kMotivating.str()));
  auto function = module->lookupSymbol<func::FuncOp>("f");
  auto generics = llvm::to_vector(function.getOps<linalg::GenericOp>());
  REQUIRE(generics.size() == 5);
  auto merged = generics[4];
  REQUIRE(merged->getNumResults() == 2);
  auto *ret = function.front().getTerminator();
  auto barrierInput = [&](unsigned result) {
    auto barrier = ret->getOperand(result)
                       .getDefiningOp<IREE::TensorExt::ComputeBarrierEndOp>();
    REQUIRE(barrier);
    return barrier.getValue();
  };
  CHECK(barrierInput(0) == merged.getResult(1));
  CHECK(barrierInput(1) == merged.getResult(0));
}

TEST_CASE("Sibling compute barrier read before the tail stays separate",
          "[fuse-sibling-epilogue]") {
  MLIRContext context;
  CHECK(
      unchanged(context, withEarlyUse(withBarriers(kMotivating.str()), "%rb")));
}

TEST_CASE("Ops inside a dispatch region stay separate",
          "[fuse-sibling-epilogue]") {
  MLIRContext context;
  CHECK(unchanged(context, insideDispatch(kMotivating.str())));
}

TEST_CASE("Siblings stop merging at the dispatch operand limit",
          "[fuse-sibling-epilogue]") {
  MLIRContext context;
  auto mergedResults = [&](const std::string &ir) {
    auto module = runPass(context, ir);
    auto function = module->lookupSymbol<func::FuncOp>("f");
    auto generics = llvm::to_vector(function.getOps<linalg::GenericOp>());
    return generics.back()->getNumResults();
  };
  CHECK(mergedResults(withExtraSiblings(kMotivating.str(), 6)) == 8);
  CHECK(mergedResults(withExtraSiblings(kMotivating.str(), 7)) == 8);

  auto exactlyAtLimit = withExtraSiblings(kMotivating.str(), 7);
  replaceOnce(exactlyAtLimit, "ins(%s, %y0 ", "ins(%s, %s ");
  CHECK(mergedResults(exactlyAtLimit) == 9);

  auto capturedOverLimit = exactlyAtLimit;
  replaceOnce(capturedOverLimit, "%y6: tensor<?x5120xf32>)",
              "%y6: tensor<?x5120xf32>, %w: tensor<4xf32>)");
  const auto lastSibling = capturedOverLimit.find("%extra6 = linalg.generic");
  REQUIRE(lastSibling != std::string::npos);
  const std::string add = "%t = arith.addf %a, %b : f32";
  const auto addOffset = capturedOverLimit.find(add, lastSibling);
  REQUIRE(addOffset != std::string::npos);
  capturedOverLimit.replace(addOffset, add.size(),
                            "%v = tensor.extract %w[%c0] : tensor<4xf32>\n"
                            "      %t = arith.addf %a, %v : f32");
  CHECK(mergedResults(capturedOverLimit) == 8);
}

TEST_CASE("Sibling with static shapes merges", "[fuse-sibling-epilogue]") {
  MLIRContext context;
  std::string ir = kMotivating.str();
  replaceOnce(ir, "    %c0 = arith.constant 0 : index\n", "");
  replaceOnce(ir, "    %n = tensor.dim %x, %c0 : tensor<?x5120xbf16>\n", "");
  replaceAll(ir, "tensor.empty(%n)", "tensor.empty()");
  replaceAll(ir, "?x5120", "2x5120");
  replaceAll(ir, "?xf32", "2xf32");
  auto module = runPass(context, ir);
  auto merged = checkMerged(*module);
  yieldedBy<arith::TruncFOp>(merged, 0);
  yieldedBy<arith::TruncFOp>(merged, 1);
}

TEST_CASE("Sibling without a cast merges", "[fuse-sibling-epilogue]") {
  MLIRContext context;
  std::string ir = kMotivating.str();
  std::string resid = takeGeneric(ir, "%resid");
  replaceOnce(resid, "outs(%e16 : tensor<?x5120xbf16>)",
              "outs(%e32 : tensor<?x5120xf32>)");
  replaceOnce(resid, "%o: bf16", "%o: f32");
  replaceOnce(resid, "arith.truncf %a : f32 to bf16",
              "arith.mulf %a, %a : f32");
  replaceOnce(resid, "yield %t : bf16", "yield %t : f32");
  replaceOnce(resid, "-> tensor<?x5120xbf16>", "-> tensor<?x5120xf32>");
  replaceOnce(ir, "    %fill = ", resid + "    %fill = ");
  replaceOnce(ir, "-> (tensor<?x5120xbf16>", "-> (tensor<?x5120xf32>");
  replaceOnce(ir, "return %resid, %normed : tensor<?x5120xbf16>",
              "return %resid, %normed : tensor<?x5120xf32>");
  auto module = runPass(context, ir);
  auto merged = checkMerged(*module);
  yieldedBy<arith::TruncFOp>(merged, 0);
  auto square = yieldedBy<arith::MulFOp>(merged, 1);
  Value shared = inputRead(merged, square.getLhs());
  CHECK(inputRead(merged, square.getRhs()) == shared);
  auto sum = shared.getDefiningOp<linalg::GenericOp>();
  REQUIRE(sum);
  yieldedBy<arith::AddFOp>(sum, 0);
}

TEST_CASE("Sibling with a broadcast input merges", "[fuse-sibling-epilogue]") {
  MLIRContext context;
  std::string ir = kMotivating.str();
  std::string resid = takeGeneric(ir, "%resid");
  replaceOnce(resid, "indexing_maps = [#id, #id]",
              "indexing_maps = [#id, affine_map<(d0, d1) -> (d1)>, #id]");
  replaceOnce(resid, "ins(%s : tensor<?x5120xf32>)",
              "ins(%s, %w : tensor<?x5120xf32>, tensor<5120xf32>)");
  replaceOnce(resid, "%a: f32,", "%a: f32, %b: f32,");
  replaceOnce(resid, "%t = arith.truncf %a",
              "%p = arith.addf %a, %b : f32\n      %t = arith.truncf %p");
  replaceOnce(ir, "    %fill = ", resid + "    %fill = ");
  replaceOnce(ir, "%r: tensor<?x5120xbf16>)",
              "%r: tensor<?x5120xbf16>, %w: tensor<5120xf32>)");
  auto module = runPass(context, ir);
  auto merged = checkMerged(*module);
  auto trunc = yieldedBy<arith::TruncFOp>(merged, 1);
  auto sum = trunc.getIn().getDefiningOp<arith::AddFOp>();
  REQUIRE(sum);
  Value weight = module->lookupSymbol<func::FuncOp>("f").front().getArgument(2);
  CHECK(inputRead(merged, sum.getRhs()) == weight);
  auto argument = dyn_cast<BlockArgument>(sum.getRhs());
  REQUIRE(argument);
  auto map = merged.getIndexingMapsArray()[argument.getArgNumber()];
  CHECK(map == AffineMap::get(2, 0, getAffineDimExpr(1, &context)));
}

TEST_CASE("Two siblings merge in order", "[fuse-sibling-epilogue]") {
  MLIRContext context;
  std::string ir = kMotivating.str();
  replaceOnce(ir, "    %fill = ", R"mlir(
    %resid2 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%s : tensor<?x5120xf32>) outs(%e32 : tensor<?x5120xf32>) {
    ^bb0(%a: f32, %o: f32):
      %t = arith.negf %a : f32
      linalg.yield %t : f32
    } -> tensor<?x5120xf32>
    %fill = )mlir");
  replaceOnce(ir, "-> (tensor<?x5120xbf16>",
              "-> (tensor<?x5120xbf16>, tensor<?x5120xf32>");
  replaceOnce(ir, "return %resid, %normed : tensor<?x5120xbf16>",
              "return %resid, %resid2, %normed : tensor<?x5120xbf16>, "
              "tensor<?x5120xf32>");
  auto module = runPass(context, ir);
  auto merged = checkMerged(*module, 2);
  auto normed = yieldedBy<arith::TruncFOp>(merged, 0);
  auto cast = yieldedBy<arith::TruncFOp>(merged, 1);
  auto negated = yieldedBy<arith::NegFOp>(merged, 2);
  Value shared = inputRead(merged, cast.getIn());
  CHECK(inputRead(merged, negated.getOperand()) == shared);
  CHECK(inputRead(merged, normed.getIn()) != shared);
}

TEST_CASE("Sibling that depends on the root stays separate",
          "[fuse-sibling-epilogue]") {
  MLIRContext context;
  std::string ir = kMotivating.str();
  std::string resid = takeGeneric(ir, "%resid");
  replaceOnce(resid, "indexing_maps = [#id, #id]",
              "indexing_maps = [#id, #row, #id]");
  replaceOnce(resid, "ins(%s : tensor<?x5120xf32>)",
              "ins(%s, %inv : tensor<?x5120xf32>, tensor<?xf32>)");
  replaceOnce(resid, "%a: f32,", "%a: f32, %b: f32,");
  replaceOnce(resid, "%t = arith.truncf %a",
              "%p = arith.addf %a, %b : f32\n      %t = arith.truncf %p");
  replaceOnce(ir, "    %scaled = ", resid + "    %scaled = ");
  CHECK(unchanged(context, ir));
}

TEST_CASE("Sibling that reads through a non-identity map stays separate",
          "[fuse-sibling-epilogue]") {
  MLIRContext context;
  std::string ir = kMotivating.str();
  std::string resid = takeGeneric(ir, "%resid");
  replaceOnce(resid, "indexing_maps = [#id, #id]",
              "indexing_maps = [affine_map<(d0, d1) -> (d0, 0)>, #id]");
  replaceOnce(ir, "    %fill = ", resid + "    %fill = ");
  CHECK(unchanged(context, ir));
}

TEST_CASE("Norm without a sibling stays unchanged", "[fuse-sibling-epilogue]") {
  MLIRContext context;
  std::string ir = kMotivating.str();
  takeGeneric(ir, "%resid");
  replaceOnce(ir, "-> (tensor<?x5120xbf16>, tensor<?x5120xbf16>)",
              "-> tensor<?x5120xbf16>");
  replaceOnce(
      ir, "return %resid, %normed : tensor<?x5120xbf16>, tensor<?x5120xbf16>",
      "return %normed : tensor<?x5120xbf16>");
  CHECK(unchanged(context, ir));
}

TEST_CASE("Sibling stays separate from a lower-rank tail",
          "[fuse-sibling-epilogue]") {
  MLIRContext context;
  std::string ir = kMotivating.str();
  takeGeneric(ir, "%scaled");
  takeGeneric(ir, "%normed");
  replaceOnce(ir, "-> (tensor<?x5120xbf16>, tensor<?x5120xbf16>)",
              "-> (tensor<?x5120xbf16>, tensor<?xf32>)");
  replaceOnce(
      ir, "return %resid, %normed : tensor<?x5120xbf16>, tensor<?x5120xbf16>",
      "return %resid, %inv : tensor<?x5120xbf16>, tensor<?xf32>");
  CHECK(unchanged(context, ir));
}
} // namespace
