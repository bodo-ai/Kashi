#include "../lib/kernel_manifest_detail.h"

#include <random>

#include <catch2/catch_test_macros.hpp>

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "kashi/grid_module.h"
#include "mlir/Dialect/Affine/IR/AffineDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Parser/Parser.h"

namespace {
using namespace mlir;
namespace HAL = mlir::iree_compiler::IREE::HAL;
namespace fs = std::filesystem;
using Counts = std::array<int64_t, 3>;

struct Grids {
  MLIRContext context;
  OpBuilder builder{&context};
  Location loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> module{ModuleOp::create(loc)};
  HAL::ExecutableVariantOp variant;
  std::vector<kashi::KernelIdentity> records;
  fs::path dir = fs::temp_directory_path() /
                 ("kashi-grids-" + std::to_string(std::random_device{}()));

  Grids() {
    REQUIRE(fs::create_directory(dir));
    context.loadDialect<HAL::HALDialect, affine::AffineDialect,
                        arith::ArithDialect, func::FuncDialect>();
    builder.setInsertionPointToStart(module->getBody());
    auto exe = HAL::ExecutableOp::create(builder, loc, "exe");
    builder.setInsertionPointToStart(&exe.getBlock());
    variant = HAL::ExecutableVariantOp::create(
        builder, loc, "variant",
        HAL::ExecutableTargetAttr::get(&context, "llvm-cpu", "test"));
  }

  ~Grids() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }

  HAL::ExecutableExportOp add(StringRef body) {
    auto name =
        builder.getStringAttr("kashi_kernel_" + std::to_string(records.size()));
    records.push_back({"exe", name.getValue(), name.getValue()});
    builder.setInsertionPointToStart(&variant.getBlock());
    auto op = HAL::ExecutableExportOp::create(
        builder, loc, name,
        builder.getIndexAttr(static_cast<int64_t>(records.size() - 1)),
        HAL::PipelineLayoutAttr::get(&context, {}, 0, std::nullopt),
        ArrayAttr{}, IntegerAttr{}, IntegerAttr{});
    if (body.empty()) {
      return op;
    }
    auto source = ("func.func @count(%dev: !hal.device, %n: index, %d: index) "
                   "-> (index, index, index) {\n" +
                   body + "\n}")
                      .str();
    auto parsed = parseSourceString<ModuleOp>(source, &context);
    REQUIRE(parsed);
    auto f = parsed->lookupSymbol<func::FuncOp>("count");
    op.getWorkgroupCount().takeBody(f.getBody());
    auto *ret = op.getWorkgroupCountBody()->getTerminator();
    builder.setInsertionPoint(ret);
    HAL::ReturnOp::create(builder, loc, ret->getOperands());
    ret->erase();
    return op;
  }

  LogicalResult
  compile(kashi::IreeBackend backend = kashi::IreeBackend::LLVMCPU) {
    return kashi::collectTargetLaunchInfo(*module, dir, backend, records);
  }
};

constexpr auto fixedGrid = R"mlir(
  %a = arith.constant 2 : index
  %b = arith.addi %a, %a overflow<nsw, nuw> : index
  return %b, %a, %a : index, index, index
)mlir";

TEST_CASE("HAL constant counts need no host image") {
  Grids grids;
  auto op = grids.add(fixedGrid);
  op.setWorkgroupSizeAttr(grids.builder.getIndexArrayAttr({64, 2, 1}));
  op.setWorkgroupLocalMemoryAttr(grids.builder.getIndexAttr(256));
  REQUIRE(succeeded(grids.compile()));
  auto &record = grids.records.front();
  CHECK(std::get<Counts>(record.grid) == Counts{4, 2, 2});
  CHECK(record.workgroupSize == Counts{64, 2, 1});
  CHECK(record.workgroupLocalMemoryBytes == 256);
  CHECK(fs::is_empty(grids.dir));
}

TEST_CASE("GPU exports validate the lowered LLVM definition before linking") {
  Grids grids;
  auto &builder = grids.builder;
  auto &context = grids.context;
  context.loadDialect<LLVM::LLVMDialect>();
  auto op = grids.add(fixedGrid);
  op.setWorkgroupSizeAttr(builder.getIndexArrayAttr({64, 1, 1}));
  auto &identity = grids.records.front();
  identity.alignments = {8, 32};
  identity.arguments.emplace_back(kashi::ScalarKind::I32);
  auto backend = kashi::IreeBackend::CUDA;
  auto global = LLVM::LLVMPointerType::get(&context, 1);
  SmallVector<Type> params{global, global, builder.getI32Type()};
  Type result = LLVM::LLVMVoidType::get(&context);
  Attribute marker;
  Attribute alignment = builder.getI32IntegerAttr(16);
  uint64_t expectedAlignment = 16;
  StringRef attribute = "llvm.noalias";
  unsigned index = 0;
  bool accepted = false;
  bool declaration = false;
  bool variadic = false;
  SECTION("CUDA needs no kernel marker") { accepted = true; }
  SECTION("register hints do not change launch argument packing") {
    attribute = "llvm.inreg";
    accepted = true;
  }
  SECTION("unused binding") {
    attribute = "llvm.readnone";
    accepted = true;
  }
  SECTION("declaration only") { declaration = true; }
  SECTION("variadic") { variadic = true; }
  SECTION("nonvoid") { result = builder.getI32Type(); }
  SECTION("wrong count") {
    identity.arguments.emplace_back(kashi::ScalarKind::I32);
  }
  SECTION("wrong address space") {
    params[0] = LLVM::LLVMPointerType::get(&context, 3);
  }
  SECTION("constant before binding") { std::swap(params[0], params[2]); }
  SECTION("wrong constant type") { params[2] = builder.getI64Type(); }
  SECTION("by-value parameter") { attribute = "llvm.byval"; }
  SECTION("indirect return parameter") { attribute = "llvm.sret"; }
  SECTION("zero alignment") { alignment = builder.getI32IntegerAttr(0); }
  SECTION("largest power-of-two alignment representable in uint64_t") {
    alignment = builder.getIntegerAttr(builder.getIntegerType(128),
                                       llvm::APInt::getOneBitSet(128, 63));
    expectedAlignment = uint64_t{1} << 63;
    accepted = true;
  }
  SECTION("alignment exceeds uint64_t") {
    alignment = builder.getIntegerAttr(builder.getIntegerType(128),
                                       llvm::APInt::getOneBitSet(128, 64));
  }
  SECTION("non-power-of-two alignment") {
    alignment = builder.getI32IntegerAttr(3);
  }
  SECTION("noninteger alignment") { alignment = builder.getUnitAttr(); }
  SECTION("constant alignment") { index = 2; }
#ifdef KASHI_ENABLE_ROCM_CODEGEN
  SECTION("HIP requires a unit kernel marker") {
    backend = kashi::IreeBackend::ROCM;
    SECTION("missing marker") {}
    SECTION("disabled marker") { marker = builder.getBoolAttr(false); }
    SECTION("marked HIP kernel") {
      marker = builder.getUnitAttr();
      attribute = "llvm.inreg";
      accepted = true;
    }
  }
#endif
  builder.setInsertionPointToEnd(&grids.variant.getBlock());
  auto inner = ModuleOp::create(builder, grids.loc);
  builder.setInsertionPointToStart(inner.getBody());
  auto type = LLVM::LLVMFunctionType::get(result, params, variadic);
  auto kernel =
      LLVM::LLVMFuncOp::create(builder, grids.loc, op.getSymName(), type);
  if (!declaration) {
    builder.setInsertionPointToStart(kernel.addEntryBlock(builder));
    LLVM::ReturnOp::create(builder, grids.loc, ValueRange{});
  }
  if (marker) {
    kernel->setAttr("rocdl.kernel", marker);
  }
  Attribute value = builder.getUnitAttr();
  if (attribute == "llvm.byval" || attribute == "llvm.sret") {
    value = TypeAttr::get(builder.getI32Type());
  }
  kernel.setArgAttr(0, attribute, value);
  kernel.setArgAttr(index, "llvm.align", alignment);
  kernel.setArgAttr(1, "llvm.align", builder.getI32IntegerAttr(16));
  REQUIRE(succeeded(grids.compile(backend)) == accepted);
  if (accepted) {
    CHECK(identity.alignments == std::vector<uint64_t>{expectedAlignment, 32});
  }
}

TEST_CASE("HAL host grids preserve IREE arithmetic for valid workloads") {
  Grids grids;
  grids.add(fixedGrid);
  auto original = grids.add(R"mlir(
    %x = arith.divsi %n, %d : index
    %c = arith.cmpi ult, %n, %d : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %y = arith.select %c, %one, %two : index
    return %x, %y, %one : index, index, index
  )mlir");
  grids.add(R"mlir(
    %x = affine.apply affine_map<(d0)[s0] -> (d0 ceildiv s0)>(%n)[%d]
    %y = affine.apply affine_map<(d0)[s0] -> (d0 floordiv s0)>(%n)[%d]
    %z = affine.apply affine_map<(d0)[s0] -> (d0 mod s0)>(%n)[%d]
    return %x, %y, %z : index, index, index
  )mlir");
  grids.add(R"mlir(
    %x = arith.ceildivui %n, %d : index
    %one = arith.constant 1 : index
    return %x, %one, %one : index, index, index
  )mlir");
  grids.add(R"mlir(
    %a = arith.index_cast %n : index to i64
    %b = arith.index_cast %d : index to i64
    %sum, %carry = arith.addui_extended %a, %b : i64, i1
    %x = arith.index_cast %sum : i64 to index
    %y = arith.index_castui %carry : i1 to index
    %z = arith.shli %n, %d : index
    return %x, %y, %z : index, index, index
  )mlir");
  grids.add(R"mlir(
    %i = arith.index_cast %n : index to i64
    %f = arith.uitofp %i : i64 to f64
    %half = arith.constant 0.5 : f64
    %scaled = arith.mulf %f, %half : f64
    %count = arith.fptoui %scaled : f64 to i64
    %x = arith.index_cast %count : i64 to index
    return %x, %d, %d : index, index, index
  )mlir");
  REQUIRE(succeeded(grids.compile()));
  CHECK(isa<HAL::ReturnOp>(original.getWorkgroupCountBody()->getTerminator()));
  CHECK(std::get<Counts>(grids.records.front().grid) == Counts{4, 2, 2});
  kashi::GridModule module(grids.dir / "grid.bc");
  REQUIRE_THROWS_AS(module.lookup("missing_grid"), std::runtime_error);
  auto run = [&](size_t i, std::array<int64_t, 2> input) {
    const auto &grid = std::get<kashi::DynamicGrid>(grids.records[i].grid);
    REQUIRE(grid.workloadArgCount == 2);
    auto fn = module.lookup(grid.entry);
    Counts result{};
    fn(input.data(), result.data());
    return result;
  };
  CHECK(run(1, {-7, 3}) == Counts{-2, 2, 1});
  CHECK(run(1, {1, 3}) == Counts{0, 1, 1});
  CHECK(run(2, {7, 3}) == Counts{3, 2, 1});
  CHECK(run(2, {-7, 3}) == Counts{-2, -3, 2});
  CHECK(run(3, {0, 64}) == Counts{0, 1, 1});
  CHECK(run(3, {128, 64}) == Counts{2, 1, 1});
  CHECK(run(3, {129, 64}) == Counts{3, 1, 1});
  CHECK(run(3, {INT64_C(1) << 40, INT64_C(1) << 32}) == Counts{256, 1, 1});
  CHECK(run(4, {3, 2}) == Counts{5, 0, 12});
  CHECK(run(4, {-1, 1}) == Counts{0, 1, -2});
  CHECK(run(5, {15, 1}) == Counts{7, 1, 1});
}

TEST_CASE("HAL static counts include both uint32 endpoints") {
  Grids grids;
  grids.add(R"mlir(
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %max = arith.constant 4294967295 : index
    return %zero, %one, %max : index, index, index
  )mlir");
  REQUIRE(succeeded(grids.compile()));
  CHECK(std::get<Counts>(grids.records.front().grid) ==
        Counts{0, 1, UINT32_MAX});
  CHECK(fs::is_empty(grids.dir));
}

TEST_CASE("Invalid HAL launches fail before grid bitcode emission") {
  Grids grids;
  auto backend = kashi::IreeBackend::LLVMCPU;
  SECTION("missing body") { grids.add(""); }
  SECTION("missing export") {
    grids.records.push_back({"exe", "entry", "missing"});
  }
  SECTION("duplicate target") {
    auto op = grids.add(fixedGrid);
    grids.add(fixedGrid).setSymNameAttr(op.getSymNameAttr());
  }
  SECTION("missing GPU definition") {
    backend = kashi::IreeBackend::CUDA;
    grids.add(fixedGrid).setWorkgroupSizeAttr(
        grids.builder.getIndexArrayAttr({64, 1, 1}));
  }
  SECTION("missing GPU dimensions") {
    backend = kashi::IreeBackend::CUDA;
    grids.add(fixedGrid);
  }
  SECTION("short block") {
    grids.add(fixedGrid).setWorkgroupSizeAttr(
        grids.builder.getIndexArrayAttr({1, 2}));
  }
  SECTION("zero block") {
    grids.add(fixedGrid).setWorkgroupSizeAttr(
        grids.builder.getIndexArrayAttr({1, 0, 1}));
  }
  SECTION("negative memory") {
    grids.add(fixedGrid).setWorkgroupLocalMemoryAttr(
        grids.builder.getIndexAttr(-1));
  }
  SECTION("non-index workload") {
    grids.add(fixedGrid).getWorkgroupCountBody()->getArgument(1).setType(
        grids.builder.getI32Type());
  }
  SECTION("missing device") {
    grids.add(fixedGrid).getWorkgroupCountBody()->eraseArgument(0);
  }
  SECTION("device use") {
    auto *block = grids.add(fixedGrid).getWorkgroupCountBody();
    grids.builder.setInsertionPointToStart(block);
    UnrealizedConversionCastOp::create(grids.builder, grids.loc,
                                       grids.builder.getIndexType(),
                                       block->getArgument(0));
  }
  SECTION("short return") {
    grids.add(fixedGrid).getWorkgroupCountBody()->getTerminator()->eraseOperand(
        1);
  }
  SECTION("side effects") {
    auto op = grids.add(fixedGrid);
    grids.builder.setInsertionPoint(
        op.getWorkgroupCountBody()->getTerminator());
    func::CallOp::create(grids.builder, grids.loc, "external", TypeRange{},
                         ValueRange{});
  }
  SECTION("negative count") {
    grids.add(
        "%x = arith.constant -1 : index\n return %x,%x,%x : index,index,index");
  }
  SECTION("oversized count") {
    grids.add("%x = arith.constant 4294967296 : index\n return %x,%x,%x : "
              "index,index,index");
  }
  SECTION("captured operand") {
    auto op = grids.add(fixedGrid);
    grids.builder.setInsertionPoint(op);
    auto value = arith::ConstantIndexOp::create(grids.builder, grids.loc, 1);
    op.getWorkgroupCountBody()->getTerminator()->setOperand(1, value);
  }
  REQUIRE(failed(grids.compile(backend)));
  CHECK(fs::is_empty(grids.dir));
}
} // namespace
