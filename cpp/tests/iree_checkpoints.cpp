#include "kashi/iree_compiler.h"
#include "kashi/kernel_manifest.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#ifdef __linux__
#include <signal.h>
#endif

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Utils/FlatbufferUtils.h"
#include "iree/schemas/cuda_executable_def_builder.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "llvm/Support/JSON.h"

namespace {
namespace fs = std::filesystem;
using kashi::IreeBackend;
using kashi::ScalarKind;
using kashi::TensorAccess;
using kashi::TensorArgument;

/// Read the bytes at `path` unchanged, failing the test if it cannot be opened.
std::string readBinaryFile(const fs::path &path) {
  std::ifstream input(path, std::ios::binary);
  REQUIRE(input.good());
  return {std::istreambuf_iterator<char>(input),
          std::istreambuf_iterator<char>()};
}

struct Artifacts {
  fs::path directory =
      fs::temp_directory_path() /
      ("kashi-checkpoints-" + std::to_string(std::random_device{}()));
  /// Create an isolated directory for the invocation's artifacts.
  Artifacts() { REQUIRE(fs::create_directory(directory)); }
  /// Remove test artifacts without throwing during failure unwinding.
  ~Artifacts() {
    std::error_code error;
    fs::remove_all(directory, error);
  }
  std::string read(const char *file) const {
    return readBinaryFile(directory / file);
  }
};

/// Check the report against hand-derived totals for every enabled pass.
void checkOptimizationCounts(const Artifacts &artifacts,
                             const std::array<int64_t, 9> &expected) {
  auto report = llvm::json::parse(artifacts.read("optimization-counts.json"));
  REQUIRE(static_cast<bool>(report));
  const auto *counts = report->getAsObject();
  REQUIRE(counts);
  constexpr std::array names = {
      "kashi-eliminate-redundant-resize", "kashi-fold-identity-dtype-casts",
      "kashi-fold-inverse-views",         "kashi-fuse-residual-fp8-quant",
      "kashi-fuse-sibling-epilogue",      "kashi-fuse-sibling-pointwise",
      "kashi-fuse-whole-head-rope",       "kashi-localize-index-generators",
      "kashi-sink-rotary-normalization"};
  for (std::size_t index = 0; index < names.size(); ++index) {
    CAPTURE(names[index]);
    CHECK(counts->getInteger(names[index]) == expected[index]);
  }
}

constexpr auto fixture = R"mlir(
module {
  func.func @main(%x: !torch.vtensor<[1024],f32>) -> !torch.vtensor<[1024],f32> {
    %y = torch.aten.relu %x : !torch.vtensor<[1024],f32> -> !torch.vtensor<[1024],f32>
    %z = torch.aten.neg %y : !torch.vtensor<[1024],f32> -> !torch.vtensor<[1024],f32>
    return %z : !torch.vtensor<[1024],f32>
  }
}
)mlir";

constexpr auto optimizationFixture = R"mlir(
module {
  func.func @main(%x: !torch.vtensor<[2,2],f32>) -> !torch.vtensor<[2,2],f32> {
    %two = torch.constant.int 2
    %four = torch.constant.int 4
    %dtype = torch.constant.int 6
    %false = torch.constant.bool false
    %none = torch.constant.none
    %contiguous = torch.constant.int 0
    %matrix = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %vector = torch.prim.ListConstruct %four : (!torch.int) -> !torch.list<int>
    %base = torch.aten.clone %x, %contiguous : !torch.vtensor<[2,2],f32>, !torch.int -> !torch.vtensor<[2,2],f32>
    %flat = torch.aten.view %base, %vector {kashi.dense_view} : !torch.vtensor<[2,2],f32>, !torch.list<int> -> !torch.vtensor<[4],f32>
    %restored = torch.aten.view %flat, %matrix {kashi.dense_view} : !torch.vtensor<[4],f32>, !torch.list<int> -> !torch.vtensor<[2,2],f32>
    %identity = torch.aten.reshape %restored, %matrix {kashi.dense_view} : !torch.vtensor<[2,2],f32>, !torch.list<int> -> !torch.vtensor<[2,2],f32>
    %cast1 = torch.aten.to.dtype %identity, %dtype, %false, %false, %none : !torch.vtensor<[2,2],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2,2],f32>
    %cast2 = torch.aten.to.dtype %cast1, %dtype, %false, %false, %none : !torch.vtensor<[2,2],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2,2],f32>
    %out = torch.aten.neg %cast2 : !torch.vtensor<[2,2],f32> -> !torch.vtensor<[2,2],f32>
    return %out : !torch.vtensor<[2,2],f32>
  }
}
)mlir";

constexpr auto twoSegments = R"mlir(
module {
  func.func @main(%x: !torch.vtensor<[1024],f32>) -> !torch.vtensor<[1024],f32> {
    %y = torch.aten.relu %x : !torch.vtensor<[1024],f32> -> !torch.vtensor<[1024],f32>
    torch.operator "torch.test.barrier"(%y) : (!torch.vtensor<[1024],f32>) -> ()
    %z = torch.aten.neg %y : !torch.vtensor<[1024],f32> -> !torch.vtensor<[1024],f32>
    return %z : !torch.vtensor<[1024],f32>
  }
}
)mlir";

/// Build a serialized CUDA executable fixture with a configurable export.
mlir::OwningOpRef<mlir::ModuleOp>
makeCudaExecutable(mlir::MLIRContext &context,
                   std::optional<std::string_view> ptx, uint32_t ordinal,
                   std::string_view kernelName = "kernel",
                   bool duplicateExport = false) {
  namespace HAL = mlir::iree_compiler::IREE::HAL;
  using mlir::iree_compiler::FlatbufferBuilder;
  context.loadDialect<HAL::HALDialect>();
  mlir::OpBuilder builder(&context);
  auto loc = builder.getUnknownLoc();
  mlir::OwningOpRef<mlir::ModuleOp> module(mlir::ModuleOp::create(loc));
  builder.setInsertionPointToStart(module->getBody());
  auto executable = HAL::ExecutableOp::create(builder, loc, "linked");
  builder.setInsertionPointToStart(&executable.getBlock());

  FlatbufferBuilder fb;
  REQUIRE(iree_hal_cuda_ExecutableDef_start_as_root(fb) == 0);
  auto ptxString = ptx ? fb.createString(*ptx) : 0;
  REQUIRE(iree_hal_cuda_ModuleDef_start(fb) == 0);
  if (ptx) {
    REQUIRE(ptxString != 0);
    REQUIRE(iree_hal_cuda_ModuleDef_ptx_image_add(fb, ptxString) == 0);
  }
  auto image = iree_hal_cuda_ModuleDef_end(fb);
  auto kernel = fb.createString(kernelName);
  auto name = fb.createString("stable");
  iree_hal_cuda_BlockDims_t dims{1, 1, 1};
  // Omit optional offsets rather than passing null offsets to create().
  REQUIRE(iree_hal_cuda_ExportDef_start(fb) == 0);
  REQUIRE(iree_hal_cuda_ExportDef_module_ordinal_add(fb, ordinal) == 0);
  REQUIRE(iree_hal_cuda_ExportDef_kernel_name_add(fb, kernel) == 0);
  REQUIRE(iree_hal_cuda_ExportDef_block_dims_add(fb, &dims) == 0);
  REQUIRE(iree_hal_cuda_ExportDef_export_name_add(fb, name) == 0);
  auto entry = iree_hal_cuda_ExportDef_end(fb);
  REQUIRE(image != 0);
  REQUIRE(entry != 0);
  auto modules = fb.createOffsetVec({image});
  auto exports = duplicateExport ? fb.createOffsetVec({entry, entry})
                                 : fb.createOffsetVec({entry});
  REQUIRE(iree_hal_cuda_ExecutableDef_modules_add(fb, modules) == 0);
  REQUIRE(iree_hal_cuda_ExecutableDef_exports_add(fb, exports) == 0);
  REQUIRE(iree_hal_cuda_ExecutableDef_end_as_root(fb) != 0);
  HAL::ExecutableBinaryOp::create(
      builder, loc, "cuda", builder.getStringAttr("cuda-nvptx-fb"),
      fb.getHeaderPrefixedBufferAttr(
          &context, iree_hal_cuda_ExecutableDef_file_identifier, 0));
  return module;
}

#ifdef __APPLE__
constexpr auto cpuFormat = "system-dylib-fixture";
constexpr auto cpuImageName = "kernel_0.dylib";
#else
constexpr auto cpuFormat = "system-elf-fixture";
constexpr auto cpuImageName = "kernel_0.so";
#endif

struct CpuFixtureMode {
  /// Save the current fixture mode, then select `mode` for this test scope.
  explicit CpuFixtureMode(const char *mode) {
    if (const char *oldMode = std::getenv(variable)) {
      previous = oldMode;
    }
    REQUIRE(setenv(variable, mode, 1) == 0);
  }
  /// Disallow copying so only one guard restores the saved environment value.
  CpuFixtureMode(const CpuFixtureMode &) = delete;
  /// Disallow assignment so an active guard cannot lose its saved value.
  CpuFixtureMode &operator=(const CpuFixtureMode &) = delete;
  /// Restore the previous fixture mode, including an originally unset value.
  ~CpuFixtureMode() {
    if (previous) {
      setenv(variable, previous->c_str(), 1);
    } else {
      unsetenv(variable);
    }
  }

private:
  static constexpr auto variable = "KASHI_TEST_CPU_MANIFEST_FIXTURE_MODE";
  std::optional<std::string> previous;
};

/// Pack `bytes` as a dense i8 attribute, matching IREE's CPU binary payload.
mlir::DenseIntElementsAttr makeCpuByteArray(mlir::Builder &builder,
                                            std::string_view bytes) {
  auto type = mlir::RankedTensorType::get({static_cast<int64_t>(bytes.size())},
                                          builder.getI8Type());
  return mlir::cast<mlir::DenseIntElementsAttr>(
      mlir::DenseElementsAttr::getFromRawBuffer(type,
                                                {bytes.data(), bytes.size()}));
}

/// Build a HAL module in `context` containing a CPU image from `bytes`.
/// If `duplicate` is set, add a second copy to exercise export collisions.
mlir::OwningOpRef<mlir::ModuleOp> makeCpuExecutable(mlir::MLIRContext &context,
                                                    std::string_view bytes,
                                                    bool duplicate = false) {
  namespace HAL = mlir::iree_compiler::IREE::HAL;
  context.loadDialect<HAL::HALDialect>();
  mlir::OpBuilder builder(&context);
  auto loc = builder.getUnknownLoc();
  mlir::OwningOpRef<mlir::ModuleOp> module(mlir::ModuleOp::create(loc));
  builder.setInsertionPointToStart(module->getBody());
  auto executable = HAL::ExecutableOp::create(builder, loc, "linked");
  builder.setInsertionPointToStart(&executable.getBlock());
  auto data = makeCpuByteArray(builder, bytes);
  auto format = builder.getStringAttr(cpuFormat);
  HAL::ExecutableBinaryOp::create(builder, loc, "cpu", format, data);
  if (duplicate) {
    HAL::ExecutableBinaryOp::create(builder, loc, "cpu_duplicate", format,
                                    data);
  }
  return module;
}

/// Require manifest generation for `module` to fail without writing a manifest
/// in `artifacts`, and return the diagnostic for the caller to check.
std::string cpuManifestFailure(mlir::ModuleOp module,
                               const Artifacts &artifacts) {
  std::string diagnostic;
  mlir::ScopedDiagnosticHandler handler(
      module.getContext(), [&](mlir::Diagnostic &d) { diagnostic = d.str(); });
  REQUIRE(mlir::failed(kashi::writeCpuManifest(
      module, artifacts.directory,
      {{"original", "first", "fixture_dispatch_first"}})));
  CHECK_FALSE(fs::exists(artifacts.directory / "kernel_manifest.json"));
  return diagnostic;
}

} // namespace

// Check that a deliberately failed pass leaves the next invocation usable.
TEST_CASE("A Flow pass failure does not poison the next embedded invocation") {
  Artifacts failed;
  Artifacts healthy;
  REQUIRE_THROWS_WITH(kashi::compileIreeForTesting(
                          fixture, {failed.directory, IreeBackend::LLVMCPU, {}},
                          kashi::IreeTestPipeline::FailAtFlow),
                      Catch::Matchers::ContainsSubstring("pass at flow"));
  const auto log = failed.read("iree-compile.log");
  const auto message = log.find("Kashi Flow probe failure");
  REQUIRE(message != std::string::npos);
  const auto previousLine = log.rfind('\n', message);
  const auto lineStart =
      previousLine == std::string::npos ? 0 : previousLine + 1;
  REQUIRE(log.compare(lineStart, 7, "error: ") == 0);
  REQUIRE(!fs::exists(failed.directory / "flow.mlir"));
  kashi::compileIree(fixture, {healthy.directory, IreeBackend::LLVMCPU, {}});
  REQUIRE(healthy.read("flow.mlir").find("flow.dispatch") != std::string::npos);
}

TEST_CASE("Optimization counts do not leak between compilations",
          "[optimization-counts]") {
  struct Case {
    const char *assembly;
    std::array<int64_t, 9> counts;
  };
  for (const auto &test :
       {Case{optimizationFixture, {1, 2, 1}}, Case{fixture, {}}}) {
    Artifacts artifacts;
    kashi::IreeCompileOptions options{
        artifacts.directory, IreeBackend::LLVMCPU, {}};
    options.collectOptimizationCounts = true;
    kashi::compileIree(test.assembly, options);
    checkOptimizationCounts(artifacts, test.counts);
    CHECK_FALSE(artifacts.read("kernel_manifest.json").empty());
  }
}

TEST_CASE("Driver-only compilation reports zero optimization counts",
          "[optimization-counts]") {
  Artifacts artifacts;
  kashi::IreeCompileOptions options{artifacts.directory, IreeBackend::CUDA, {}};
  options.collectOptimizationCounts = true;
  REQUIRE_FALSE(kashi::compileIree(
      "module { func.func @main(%x: !torch.vtensor<[4],f32>) -> "
      "!torch.vtensor<[4],f32> { return %x : !torch.vtensor<[4],f32> } }",
      options));
  checkOptimizationCounts(artifacts, {});
  CHECK(fs::exists(artifacts.directory / "driver.mlir"));
  CHECK_FALSE(fs::exists(artifacts.directory / "module.vmfb"));
}

TEST_CASE("Optimization count failures cannot publish successful reports",
          "[optimization-counts]") {
  Artifacts artifacts;
  kashi::IreeCompileOptions options{
      artifacts.directory, IreeBackend::LLVMCPU, {}};
  options.collectOptimizationCounts = true;
  SECTION("a failed Flow checkpoint has no partial counts") {
    REQUIRE_THROWS_WITH(
        kashi::compileIreeForTesting(optimizationFixture, options,
                                     kashi::IreeTestPipeline::FailAtFlow),
        Catch::Matchers::ContainsSubstring("pass at flow"));
    CHECK_FALSE(fs::exists(artifacts.directory / "optimization-counts.json"));
    CHECK_FALSE(fs::exists(artifacts.directory / "module.vmfb"));
  }
  SECTION("a count artifact write failure propagates") {
    REQUIRE(
        fs::create_directory(artifacts.directory / "optimization-counts.json"));
    options.target = IreeBackend::CUDA;
    REQUIRE_THROWS_WITH(
        kashi::compileIree("module { func.func @main() { return } }", options),
        Catch::Matchers::ContainsSubstring("write optimization counts failed"));
    CHECK_FALSE(
        fs::is_regular_file(artifacts.directory / "optimization-counts.json"));
    CHECK(fs::exists(artifacts.directory / "driver.mlir"));
  }
}

TEST_CASE("LLVM CPU checkpoints preserve native lowering snapshots") {
  Artifacts artifacts;
  kashi::compileIree(fixture, {artifacts.directory, IreeBackend::LLVMCPU, {}});
  REQUIRE(artifacts.read("flow.mlir").find("flow.dispatch") !=
          std::string::npos);
  REQUIRE_FALSE(fs::exists(artifacts.directory / "module.vmfb"));
  REQUIRE(artifacts.read("phases/module.flow.mlir").find("flow.dispatch") !=
          std::string::npos);
  REQUIRE(!artifacts.read("phases/module.stream.mlir").empty());
  REQUIRE(!artifacts.read("phases/module.executable-targets.mlir").empty());
}

TEST_CASE("Residual add and RMSNorm compile to one dispatch",
          "[fuse-sibling-epilogue][optimization-counts]") {
  constexpr auto residualRmsNorm = R"mlir(
module {
  func.func @main(%arg0: !torch.vtensor<[5120],bf16>, %arg1: !torch.vtensor<[?,5120],bf16>, %arg2: !torch.vtensor<[?,5120],bf16>) -> (!torch.vtensor<[?,5120],bf16>, !torch.vtensor<[?,5120],bf16>) {
    %int6 = torch.constant.int 6
    %false = torch.constant.bool false
    %false_0 = torch.constant.bool false
    %none = torch.constant.none
    %float1.000000e00 = torch.constant.float 1.000000e+00
    %int1 = torch.constant.int 1
    %int6_1 = torch.constant.int 6
    %false_2 = torch.constant.bool false
    %false_3 = torch.constant.bool false
    %none_4 = torch.constant.none
    %int6_5 = torch.constant.int 6
    %false_6 = torch.constant.bool false
    %false_7 = torch.constant.bool false
    %none_8 = torch.constant.none
    %int1_9 = torch.constant.int 1
    %int15 = torch.constant.int 15
    %false_10 = torch.constant.bool false
    %false_11 = torch.constant.bool false
    %none_12 = torch.constant.none
    %int2 = torch.constant.int 2
    %int-1 = torch.constant.int -1
    %0 = torch.prim.ListConstruct %int-1 : (!torch.int) -> !torch.list<int>
    %true = torch.constant.bool true
    %none_13 = torch.constant.none
    %float9.999990e-07 = torch.constant.float 9.9999999999999995E-7
    %int1_14 = torch.constant.int 1
    %int15_15 = torch.constant.int 15
    %false_16 = torch.constant.bool false
    %false_17 = torch.constant.bool false
    %none_18 = torch.constant.none
    %1 = torch.aten.to.dtype %arg0, %int6, %false, %false_0, %none : !torch.vtensor<[5120],bf16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[5120],f32>
    %2 = torch.aten.add.Scalar %1, %float1.000000e00, %int1 : !torch.vtensor<[5120],f32>, !torch.float, !torch.int -> !torch.vtensor<[5120],f32>
    %3 = torch.aten.to.dtype %arg1, %int6_1, %false_2, %false_3, %none_4 : !torch.vtensor<[?,5120],bf16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[?,5120],f32>
    %4 = torch.aten.to.dtype %arg2, %int6_5, %false_6, %false_7, %none_8 : !torch.vtensor<[?,5120],bf16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[?,5120],f32>
    %5 = torch.aten.add.Tensor %3, %4, %int1_9 : !torch.vtensor<[?,5120],f32>, !torch.vtensor<[?,5120],f32>, !torch.int -> !torch.vtensor<[?,5120],f32>
    %6 = torch.aten.to.dtype %5, %int15, %false_10, %false_11, %none_12 : !torch.vtensor<[?,5120],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[?,5120],bf16>
    %7 = torch.aten.pow.Tensor_Scalar %5, %int2 : !torch.vtensor<[?,5120],f32>, !torch.int -> !torch.vtensor<[?,5120],f32>
    %8 = torch.aten.mean.dim %7, %0, %true, %none_13 : !torch.vtensor<[?,5120],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[?,1],f32>
    %9 = torch.aten.add.Scalar %8, %float9.999990e-07, %int1_14 : !torch.vtensor<[?,1],f32>, !torch.float, !torch.int -> !torch.vtensor<[?,1],f32>
    %10 = torch.aten.rsqrt %9 : !torch.vtensor<[?,1],f32> -> !torch.vtensor<[?,1],f32>
    %11 = torch.aten.mul.Tensor %5, %10 : !torch.vtensor<[?,5120],f32>, !torch.vtensor<[?,1],f32> -> !torch.vtensor<[?,5120],f32>
    %12 = torch.aten.mul.Tensor %11, %2 : !torch.vtensor<[?,5120],f32>, !torch.vtensor<[5120],f32> -> !torch.vtensor<[?,5120],f32>
    %13 = torch.aten.to.dtype %12, %int15_15, %false_16, %false_17, %none_18 : !torch.vtensor<[?,5120],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[?,5120],bf16>
    return %6, %13 : !torch.vtensor<[?,5120],bf16>, !torch.vtensor<[?,5120],bf16>
  }
}
)mlir";
  Artifacts artifacts;
  kashi::IreeCompileOptions options{
      artifacts.directory, IreeBackend::LLVMCPU, {}};
  options.collectOptimizationCounts = true;
  kashi::compileIree(residualRmsNorm, options);
  checkOptimizationCounts(artifacts, {0, 0, 0, 0, 1});
  Artifacts next;
  kashi::IreeCompileOptions nextOptions{
      next.directory, IreeBackend::LLVMCPU, {}};
  nextOptions.collectOptimizationCounts = true;
  kashi::compileIree(fixture, nextOptions);
  checkOptimizationCounts(next, {});
  const auto flow = artifacts.read("flow.mlir");
  INFO(flow);
  constexpr std::string_view executable = "flow.executable private";
  int executables = 0;
  for (auto offset = flow.find(executable); offset != std::string::npos;
       offset = flow.find(executable, offset + executable.size())) {
    ++executables;
  }
  CHECK(executables == 1);
}

TEST_CASE("Native segments compute constants locally") {
  // This mask has no runtime inputs, but unlike a splat it takes a computation
  // to produce. A direct launch must compute it without a VM initializer.
  constexpr auto constantMask = R"mlir(
module {
  func.func @main() -> !torch.vtensor<[32],i1> {
    %size = torch.constant.int 32
    %none = torch.constant.none
    %no = torch.constant.bool false
    %cpu = torch.constant.device "cpu"
    %three = torch.constant.int 3
    %one = torch.constant.int 1
    %lanes = torch.aten.arange %size, %none, %none, %cpu, %no : !torch.int, !torch.none, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[32],si64>
    %rem = torch.aten.remainder.Scalar %lanes, %three : !torch.vtensor<[32],si64>, !torch.int -> !torch.vtensor<[32],si64>
    %mask = torch.aten.eq.Scalar %rem, %one : !torch.vtensor<[32],si64>, !torch.int -> !torch.vtensor<[32],i1>
    return %mask : !torch.vtensor<[32],i1>
  }
}
)mlir";
  Artifacts artifacts;
  using Catch::Matchers::ContainsSubstring;
  SECTION("LLVM CPU computes the mask inside the segment") {
    kashi::compileIree(constantMask,
                       {artifacts.directory, IreeBackend::LLVMCPU, {}});
    const auto flow = artifacts.read("flow.mlir");
    CHECK_THAT(flow, ContainsSubstring("flow.dispatch"));
    CHECK_THAT(flow, !ContainsSubstring("util.global.load"));
  }
#ifdef KASHI_TEST_CUDA_CODEGEN
  SECTION("direct CUDA computes the mask inside the segment") {
    kashi::compileIree(constantMask,
                       {artifacts.directory, IreeBackend::CUDA, "sm_80"});
    const auto flow = artifacts.read("flow.mlir");
    CHECK_THAT(flow, ContainsSubstring("flow.dispatch"));
    CHECK_THAT(flow, !ContainsSubstring("util.global.load"));
  }
#endif
}

TEST_CASE("Empty LLVM CPU partitions produce no native artifacts") {
  Artifacts artifacts;
  REQUIRE_FALSE(
      kashi::compileIree("module { func.func @main() { return } }",
                         {artifacts.directory, IreeBackend::LLVMCPU, {}}));
  REQUIRE(fs::exists(artifacts.directory / "driver.mlir"));
  REQUIRE_FALSE(fs::exists(artifacts.directory / "module.vmfb"));
  REQUIRE_FALSE(fs::exists(artifacts.directory / "kernel_manifest.json"));
  REQUIRE_FALSE(fs::exists(artifacts.directory / cpuImageName));
}

TEST_CASE("Empty CUDA partitions skip target discovery and lowering") {
  Artifacts artifacts;
  std::optional<std::string> target;
  SECTION("without a target") {}
  SECTION("with an explicit target") { target = "sm_80"; }
  auto device =
      kashi::compileIree("module { func.func @main() { return } }",
                         {artifacts.directory, IreeBackend::CUDA, target});
  REQUIRE_FALSE(device);
  REQUIRE(fs::exists(artifacts.directory / "partitioned.mlir"));
  REQUIRE(fs::exists(artifacts.directory / "driver.mlir"));
  REQUIRE_FALSE(fs::exists(artifacts.directory / "module.vmfb"));
  REQUIRE_FALSE(fs::exists(artifacts.directory / "flow.mlir"));
  REQUIRE_FALSE(fs::exists(artifacts.directory / "kernel_manifest.json"));
}

TEST_CASE("Nonempty CUDA partitions require a target after partitioning") {
  Artifacts artifacts;
  REQUIRE_THROWS_WITH(
      kashi::compileIree(fixture, {artifacts.directory, IreeBackend::CUDA, {}}),
      Catch::Matchers::ContainsSubstring("configuration failed"));
  REQUIRE(fs::exists(artifacts.directory / "partitioned.mlir"));
  REQUIRE(fs::exists(artifacts.directory / "driver.mlir"));
  REQUIRE_FALSE(fs::exists(artifacts.directory / "module.vmfb"));
}

TEST_CASE("Only proven dtype conversions stay in an IREE segment",
          "[dtype-casts]") {
  struct Case {
    std::string_view dtype;
    std::string_view format;
    bool compiled;
  };
  // The result is si32: dtype ID 3 agrees, while ID 4 requests int64. Format 1
  // preserves layout; format 2 requests channels-last layout, so it must stay
  // in the driver. The large/negative IDs would both become 3 if narrowed to
  // eight bits; reject them before any enum conversion can disguise the ID.
  for (const auto &test :
       {Case{"3", "1", true}, Case{"3", "2", false}, Case{"4", "1", false},
        Case{"259", "1", false}, Case{"-253", "1", false}}) {
    CAPTURE(test.dtype, test.format);
    Artifacts artifacts;
    const auto source = std::string(R"mlir(
module {
  func.func @main(%x: !torch.vtensor<[1,2,2,2],f32>) -> !torch.vtensor<[1,2,2,2],si32> {
    %dtype = torch.constant.int )mlir") +
                        std::string(test.dtype) + R"mlir(
    %format = torch.constant.int )mlir" +
                        std::string(test.format) + R"mlir(
    %false = torch.constant.bool false
    %before = torch.aten.relu %x : !torch.vtensor<[1,2,2,2],f32> -> !torch.vtensor<[1,2,2,2],f32>
    %cast = torch.aten.to.dtype %before, %dtype, %false, %false, %format
        : !torch.vtensor<[1,2,2,2],f32>, !torch.int, !torch.bool, !torch.bool, !torch.int -> !torch.vtensor<[1,2,2,2],si32>
    %after = torch.aten.neg %cast : !torch.vtensor<[1,2,2,2],si32> -> !torch.vtensor<[1,2,2,2],si32>
    return %after : !torch.vtensor<[1,2,2,2],si32>
  }
}
)mlir";
    kashi::compileIree(source, {artifacts.directory, IreeBackend::LLVMCPU, {}});
    const auto driver = artifacts.read("driver.mlir");
    const auto partitioned = artifacts.read("partitioned.mlir");
    CHECK((driver.find("torch.aten.to.dtype") != std::string::npos) ==
          !test.compiled);
    CHECK((partitioned.find("torch.aten.to.dtype") != std::string::npos) ==
          test.compiled);
  }
}

TEST_CASE("ROCm partitions defer target configuration until code is needed") {
  Artifacts empty;
  kashi::IreeCompileOptions options{empty.directory, IreeBackend::ROCM, {}};
  SECTION("without an architecture") {}
  SECTION("with an architecture") { options.rocmTarget = "gfx942"; }
  REQUIRE_FALSE(
      kashi::compileIree("module { func.func @main() { return } }", options));
  REQUIRE(fs::exists(empty.directory / "driver.mlir"));
  REQUIRE_FALSE(fs::exists(empty.directory / "module.vmfb"));
  REQUIRE_FALSE(fs::exists(empty.directory / "kernel_manifest.json"));

  Artifacts nonempty;
  REQUIRE_THROWS_WITH(
      kashi::compileIree(fixture, {nonempty.directory, IreeBackend::ROCM, {}}),
      Catch::Matchers::ContainsSubstring("configuration failed"));
  REQUIRE(nonempty.read("iree-compile.log")
              .find("rocm_target is required only for ROCM") !=
          std::string::npos);
}

TEST_CASE(
    "Compiler reports configuration and artifact failures at their stage") {
  Artifacts artifacts;
  const auto dir = artifacts.directory;
  REQUIRE_FALSE(kashi::parseIreeBackend("vmvx"));
  REQUIRE(kashi::parseIreeBackend("llvm-cpu") == IreeBackend::LLVMCPU);
  REQUIRE(kashi::parseIreeBackend("cuda") == IreeBackend::CUDA);
  REQUIRE(kashi::parseIreeBackend("rocm") == IreeBackend::ROCM);
  REQUIRE_FALSE(kashi::parseIreeBackend("unknown"));

  SECTION("CUDA architecture cannot be passed to LLVM CPU") {
    REQUIRE_THROWS_WITH(
        kashi::compileIree(fixture, {dir, IreeBackend::LLVMCPU, "sm_80"}),
        Catch::Matchers::ContainsSubstring("configuration failed"));
    REQUIRE(artifacts.read("iree-compile.log")
                .find("cuda_target is required only for CUDA") !=
            std::string::npos);
  }
  SECTION("ROCm architecture cannot be passed to LLVM CPU") {
    kashi::IreeCompileOptions options{dir, IreeBackend::LLVMCPU, {}};
    options.rocmTarget = "gfx942";
    REQUIRE_THROWS_WITH(
        kashi::compileIree(fixture, options),
        Catch::Matchers::ContainsSubstring("configuration failed"));
    REQUIRE(artifacts.read("iree-compile.log")
                .find("rocm_target is required only for ROCM") !=
            std::string::npos);
  }
  SECTION("the diagnostic log cannot be opened") {
    fs::create_directory(dir / "iree-compile.log");
    REQUIRE_THROWS_WITH(
        kashi::compileIree(fixture, {dir, IreeBackend::LLVMCPU, {}}),
        Catch::Matchers::ContainsSubstring("cannot open IREE diagnostic log"));
  }
  SECTION("the driver cannot be opened") {
    fs::create_directory(dir / "driver.mlir");
    REQUIRE_THROWS_WITH(
        kashi::compileIree(fixture, {dir, IreeBackend::LLVMCPU, {}}),
        Catch::Matchers::ContainsSubstring("write driver.mlir failed"));
  }
  SECTION("the native image cannot be opened") {
    REQUIRE(fs::create_directory(dir / cpuImageName));
    REQUIRE_THROWS_WITH(
        kashi::compileIree(fixture, {dir, IreeBackend::LLVMCPU, {}}),
        Catch::Matchers::ContainsSubstring(
            "resolve linked CPU exports failed"));
    REQUIRE_THAT(artifacts.read("iree-compile.log"),
                 Catch::Matchers::ContainsSubstring(cpuImageName));
    REQUIRE(fs::exists(dir / "flow.mlir"));
    REQUIRE_FALSE(fs::exists(dir / "kernel_manifest.json"));
    REQUIRE_FALSE(fs::exists(dir / "module.vmfb"));
    REQUIRE(fs::remove(dir / cpuImageName));
    kashi::compileIree(fixture, {dir, IreeBackend::LLVMCPU, {}});
    REQUIRE(fs::file_size(dir / cpuImageName) > 0);
  }
  SECTION("the entry point is not supported") {
    REQUIRE_THROWS_AS(
        kashi::compileIree("module { func.func private @other() }",
                           {dir, IreeBackend::LLVMCPU, {}}),
        kashi::UnsupportedPartition);
    REQUIRE(artifacts.read("iree-compile.log")
                .find("expected a single block in func.func @main") !=
            std::string::npos);
  }
  SECTION("the retired backend is rejected") {
    REQUIRE_THROWS_WITH(
        kashi::compileIree(fixture, {dir, kashi::parseIreeBackend("vmvx"), {}}),
        Catch::Matchers::ContainsSubstring("configuration failed"));
    REQUIRE(artifacts.read("iree-compile.log").find("llvm-cpu") !=
            std::string::npos);
  }
}

TEST_CASE("CPU manifest resolves both exports from a shared library") {
  CpuFixtureMode mode("");
  Artifacts artifacts;
  const auto bytes = readBinaryFile(KASHI_CPU_MANIFEST_FIXTURE);
  REQUIRE_FALSE(bytes.empty());

  mlir::MLIRContext context;
  auto module = makeCpuExecutable(context, bytes);

  REQUIRE(mlir::succeeded(kashi::writeCpuManifest(
      *module, artifacts.directory,
      {{"original",
        "second",
        "fixture_dispatch_second",
        {TensorArgument{"f32", TensorAccess::ReadOnly, {-1, 8}},
         ScalarKind::Index},
        {16}},
       {"original", "first", "fixture_dispatch_first"}})));
  auto json = llvm::json::parse(artifacts.read("kernel_manifest.json"));
  REQUIRE(static_cast<bool>(json));
  const auto *root = json->getAsObject();
  REQUIRE(root);
  const auto *exports = root->getObject("original");
  REQUIRE(exports);
  const auto *first = exports->getObject("first");
  const auto *second = exports->getObject("second");
  REQUIRE(first);
  REQUIRE(second);
  CHECK(first->getString("entry") == "fixture_dispatch_first");
  CHECK(second->getString("entry") == "fixture_dispatch_second");
  CHECK(first->getString("stable") == "fixture_dispatch_first");
  CHECK(second->getString("stable") == "fixture_dispatch_second");
  CHECK(first->getString("file") == cpuImageName);
  CHECK(second->getString("file") == cpuImageName);
  CHECK(first->getArray("binding_alignments")->empty());
  CHECK(second->getArray("binding_alignments")->front().getAsInteger() == 16);
  auto *arguments = second->getArray("arguments");
  REQUIRE(arguments);
  REQUIRE(arguments->size() == 2);
  auto *tensor = arguments->front().getAsObject();
  REQUIRE(tensor);
  CHECK(tensor->getString("element") == "f32");
  CHECK(tensor->getString("access") == "readonly");
  CHECK(tensor->getArray("shape")->front().getAsNull().has_value());
  CHECK(tensor->getArray("shape")->back().getAsInteger() == 8);
  CHECK(arguments->back().getAsObject()->getString("scalar") == "index");
  CHECK(artifacts.read(cpuImageName) == bytes);
}

TEST_CASE("CPU manifest rejects inconsistent linked dispatch records") {
  CpuFixtureMode mode("");
  Artifacts artifacts;
  mlir::MLIRContext context;
  auto module =
      makeCpuExecutable(context, readBinaryFile(KASHI_CPU_MANIFEST_FIXTURE));
  kashi::KernelIdentity record{
      "original",
      "second",
      "fixture_dispatch_second",
      {ScalarKind::I64, TensorArgument{"f32", TensorAccess::WriteOnly, {8}}},
      {16}};
  SECTION("binding count") { record.alignments.clear(); }
  SECTION("constant word count") {
    record.arguments.emplace_back(ScalarKind::I32);
  }
  SECTION("bad stream alignment") { record.alignments[0] = 12; }
  SECTION("unmatched symbol") { record.stableName = "missing"; }
  REQUIRE(mlir::failed(
      kashi::writeCpuManifest(*module, artifacts.directory, {record})));
  CHECK_FALSE(fs::exists(artifacts.directory / "kernel_manifest.json"));
}

TEST_CASE("CPU manifest rejects malformed executable binaries") {
  namespace HAL = mlir::iree_compiler::IREE::HAL;
  Artifacts artifacts;
  mlir::MLIRContext context;
  auto module =
      makeCpuExecutable(context, readBinaryFile(KASHI_CPU_MANIFEST_FIXTURE));
  auto executable = *module->getOps<HAL::ExecutableOp>().begin();
  auto binary = *executable.getOps<HAL::ExecutableBinaryOp>().begin();
  mlir::Builder builder(&context);
  auto expected = "expected a byte array for the CPU executable";

  SECTION("unexpected executable format") {
    binary.setFormatAttr(builder.getStringAttr("cuda-nvptx-fb"));
    expected = "expected a system LLVM CPU shared library";
  }
  SECTION("data is not dense integer elements") {
    binary.setDataAttr(builder.getStringAttr("not an integer array"));
  }
  SECTION("data uses elements wider than a byte") {
    binary.setDataAttr(builder.getI32TensorAttr({0, 1}));
  }
  SECTION("data is a splat instead of a byte array") {
    auto type = mlir::RankedTensorType::get({4}, builder.getI8Type());
    binary.setDataAttr(mlir::DenseElementsAttr::get(type, int8_t{7}));
  }

  CHECK(cpuManifestFailure(*module, artifacts) == expected);
  CHECK_FALSE(fs::exists(artifacts.directory / cpuImageName));
}

TEST_CASE("CPU manifest reports shared library and output failures") {
  Artifacts artifacts;
  auto bytes = readBinaryFile(KASHI_CPU_MANIFEST_FIXTURE);
  auto image = artifacts.directory / cpuImageName;
  const char *mode = "";
  std::string expected;
  bool duplicate = false;
  bool hasDetail = false;

  SECTION("bytes are not a loadable shared library") {
    bytes = "not a shared library";
    expected = "cannot load CPU executable:";
    hasDetail = true;
  }
  SECTION("the image destination cannot be opened") {
    REQUIRE(fs::create_directory(image));
    expected = "cannot open " + image.string() + ":";
    hasDetail = true;
  }
  SECTION("the query advertises an unsupported ABI") {
    mode = "unsupported-abi";
    expected = "unsupported CPU executable library ABI";
  }
  SECTION("the export table lacks dispatch attributes") {
    mode = "missing-attributes";
    expected = "CPU executable has an invalid export table";
  }
  SECTION("a named export has no dispatch function") {
    mode = "missing-dispatch";
    expected = "CPU executable has an invalid export";
  }
  SECTION("two images serialize the same export") {
    duplicate = true;
    expected = "ambiguous serialized CPU export: fixture_dispatch_first";
  }

  CpuFixtureMode fixtureMode(mode);
  mlir::MLIRContext context;
  auto module = makeCpuExecutable(context, bytes, duplicate);
  auto diagnostic = cpuManifestFailure(*module, artifacts);
  if (hasDetail) {
    CHECK_THAT(diagnostic, Catch::Matchers::StartsWith(expected));
  } else {
    CHECK(diagnostic == expected);
  }
}

TEST_CASE("CPU manifest rejects a library without an IREE query") {
  const auto bytes = readBinaryFile(KASHI_CPU_MANIFEST_NO_QUERY_FIXTURE);
  Artifacts artifacts;
  mlir::MLIRContext context;
  auto module = makeCpuExecutable(context, bytes);
  CHECK(cpuManifestFailure(*module, artifacts) ==
        "CPU executable is missing its library query");
}

#ifdef KASHI_TEST_ROCM_CODEGEN
TEST_CASE(
    "ROCm residual FP8 fusion links one three-result dispatch on gfx942 only") {
  constexpr auto source = R"mlir(
module attributes {kashi.enable_residual_fp8_quant} {
  func.func @main(%x: !torch.vtensor<[?,384],bf16>, %r: !torch.vtensor<[?,384],bf16>, %w: !torch.vtensor<[384],bf16>) -> (!torch.vtensor<[?,384],f8E4M3FNUZ>, !torch.vtensor<[?,3],f32>, !torch.vtensor<[?,384],bf16>) {
    %f32 = torch.constant.int 6
    %bf16 = torch.constant.int 15
    %false = torch.constant.bool false
    %true = torch.constant.bool true
    %none = torch.constant.none
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %axis = torch.constant.int -1
    %group = torch.constant.int 128
    %eps = torch.constant.float 1.0e-5
    %dims = torch.prim.ListConstruct %axis : (!torch.int) -> !torch.list<int>
    %xf = torch.aten.to.dtype %x, %f32, %false, %false, %none {kashi.dense_cast_source_device = "cuda:0", kashi.source_row_id = 0 : i64} : !torch.vtensor<[?,384],bf16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[?,384],f32>
    %rf = torch.aten.to.dtype %r, %f32, %false, %false, %none {kashi.dense_cast_source_device = "cuda:0", kashi.source_row_id = 0 : i64} : !torch.vtensor<[?,384],bf16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[?,384],f32>
    %wf = torch.aten.to.dtype %w, %f32, %false, %false, %none {kashi.dense_cast_source_device = "cuda:0"} : !torch.vtensor<[384],bf16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[384],f32>
    %sum = torch.aten.add.Tensor %xf, %rf, %one : !torch.vtensor<[?,384],f32>, !torch.vtensor<[?,384],f32>, !torch.int -> !torch.vtensor<[?,384],f32>
    %res = torch.aten.to.dtype %sum, %bf16, %false, %false, %none : !torch.vtensor<[?,384],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[?,384],bf16>
    %sq = torch.aten.pow.Tensor_Scalar %sum, %two : !torch.vtensor<[?,384],f32>, !torch.int -> !torch.vtensor<[?,384],f32>
    %mean = torch.aten.mean.dim %sq, %dims, %true, %none : !torch.vtensor<[?,384],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[?,1],f32>
    %stable = torch.aten.add.Scalar %mean, %eps, %one : !torch.vtensor<[?,1],f32>, !torch.float, !torch.int -> !torch.vtensor<[?,1],f32>
    %inv = torch.aten.rsqrt %stable : !torch.vtensor<[?,1],f32> -> !torch.vtensor<[?,1],f32>
    %unit = torch.aten.mul.Tensor %sum, %inv : !torch.vtensor<[?,384],f32>, !torch.vtensor<[?,1],f32> -> !torch.vtensor<[?,384],f32>
    %gamma = torch.aten.add.Scalar %wf, %one, %one : !torch.vtensor<[384],f32>, !torch.int, !torch.int -> !torch.vtensor<[384],f32>
    %weighted = torch.aten.mul.Tensor %unit, %gamma : !torch.vtensor<[?,384],f32>, !torch.vtensor<[384],f32> -> !torch.vtensor<[?,384],f32>
    %norm = torch.aten.to.dtype %weighted, %bf16, %false, %false, %none : !torch.vtensor<[?,384],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[?,384],bf16>
    %q, %s = torch.operator "torch.vllm.rocm_aiter_group_fp8_quant"(%norm, %group, %false) : (!torch.vtensor<[?,384],bf16>, !torch.int, !torch.bool) -> (!torch.vtensor<[?,384],f8E4M3FNUZ>, !torch.vtensor<[?,3],f32>)
    return %q, %s, %res : !torch.vtensor<[?,384],f8E4M3FNUZ>, !torch.vtensor<[?,3],f32>, !torch.vtensor<[?,384],bf16>
  }
}
)mlir";
  Artifacts artifacts;
  kashi::IreeCompileOptions options{artifacts.directory, IreeBackend::ROCM, {}};
  options.collectOptimizationCounts = true;
  SECTION("gfx950 keeps the vLLM quantizer") {
    options.rocmTarget = "gfx950";
    kashi::compileIree(source, options);
    CHECK_THAT(artifacts.read("driver.mlir"),
               Catch::Matchers::ContainsSubstring(
                   "torch.vllm.rocm_aiter_group_fp8_quant"));
    return;
  }
  SECTION("gfx942 links the fused kernel") { options.rocmTarget = "gfx942"; }
  kashi::compileIree(source, options);
  checkOptimizationCounts(artifacts, {0, 0, 0, 1});
  REQUIRE(fs::exists(artifacts.directory / "kernel_manifest.json"));
  auto manifest = llvm::json::parse(artifacts.read("kernel_manifest.json"));
  REQUIRE(manifest);
  const auto *executables = manifest->getAsObject();
  REQUIRE(executables);
  REQUIRE(executables->size() == 1);
  const auto *exports = executables->begin()->second.getAsObject();
  REQUIRE(exports);
  REQUIRE(exports->size() == 1);
  const auto *kernel = exports->begin()->second.getAsObject();
  REQUIRE(kernel);
  const auto *args = kernel->getArray("arguments");
  REQUIRE(args);
  std::vector<std::string_view> writable;
  for (const auto &arg : *args) {
    if (const auto *binding = arg.getAsObject();
        binding && binding->getString("access") == "writeonly") {
      writable.push_back(binding->getString("element").value());
    }
  }
  CHECK(writable == std::vector<std::string_view>{"f8E4M3FNUZ", "f32", "bf16"});
}
#endif

TEST_CASE("Native manifests map Flow exports to target images") {
  kashi::IreeCompileOptions options{{}, IreeBackend::LLVMCPU, {}};
  SECTION("LLVM CPU") {}
#ifdef KASHI_TEST_CUDA_CODEGEN
  SECTION("CUDA") {
    options.target = IreeBackend::CUDA;
    options.cudaTarget = "sm_80";
  }
#endif
#ifdef KASHI_TEST_ROCM_CODEGEN
  SECTION("ROCm") {
    options.target = IreeBackend::ROCM;
    options.rocmTarget = "gfx942";
  }
#endif
  for (bool occupied : {false, true}) {
    Artifacts artifacts;
    options.artifactDir = artifacts.directory;
    const auto stale = artifacts.directory / "module.vmfb";
    if (occupied) {
      REQUIRE(fs::create_directory(stale));
      REQUIRE(fs::create_directory(stale / "keep"));
    }
    kashi::compileIree(fixture, options);
    REQUIRE(fs::exists(stale) == occupied);
    if (occupied) {
      REQUIRE(fs::is_directory(stale / "keep"));
    }
    const auto flow = artifacts.read("flow.mlir");
    auto manifest = llvm::json::parse(artifacts.read("kernel_manifest.json"));
    REQUIRE(static_cast<bool>(manifest));
    auto *executables = manifest->getAsObject();
    REQUIRE(executables);
    REQUIRE_FALSE(executables->empty());
    for (const auto &executable : *executables) {
      REQUIRE(flow.find(executable.first.str()) != std::string::npos);
      auto *exports = executable.second.getAsObject();
      REQUIRE(exports);
      REQUIRE_FALSE(exports->empty());
      for (const auto &exported : *exports) {
        REQUIRE(flow.find(exported.first.str()) != std::string::npos);
        auto *kernel = exported.second.getAsObject();
        REQUIRE(kernel);
        const auto file = kernel->getString("file").value_or("");
        const auto entry = kernel->getString("entry").value_or("");
        REQUIRE_FALSE(file.empty());
        REQUIRE_FALSE(entry.empty());
        const auto image = artifacts.directory / file.str();
        REQUIRE(fs::file_size(image) > 0);
        if (options.target == IreeBackend::LLVMCPU) {
          CHECK(image.extension() == fs::path(cpuImageName).extension());
        } else if (options.target == IreeBackend::CUDA) {
          CHECK_THAT(readBinaryFile(image), Catch::Matchers::ContainsSubstring(
                                                ".entry " + entry.str() + "("));
        } else {
          CHECK_THAT(readBinaryFile(image),
                     Catch::Matchers::StartsWith("\177ELF"));
        }
      }
    }
  }
}

TEST_CASE("LLVM CPU compiles a graph with runtime tensor concatenation") {
  // Tensor lists are built in the driver. The activation must compile without
  // passing the list itself to torch-mlir's cat lowering.
  constexpr auto source = R"mlir(
module {
  func.func @main(%x: !torch.vtensor<[4],f32>, %y: !torch.vtensor<[4],f32>) -> !torch.vtensor<[8],f32> {
    %dim = torch.constant.int 0
    %items = torch.prim.ListConstruct %x, %y : (!torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>) -> !torch.list<vtensor>
    %combined = torch.aten.cat %items, %dim : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[8],f32>
    %result = torch.aten.relu %combined : !torch.vtensor<[8],f32> -> !torch.vtensor<[8],f32>
    return %result : !torch.vtensor<[8],f32>
  }
}
)mlir";
  Artifacts artifacts;
  kashi::compileIree(source, {artifacts.directory, IreeBackend::LLVMCPU, {}});
  CHECK_FALSE(fs::exists(artifacts.directory / "module.vmfb"));
  REQUIRE(fs::file_size(artifacts.directory / cpuImageName) > 0);
}

TEST_CASE("CUDA manifest checks module indices and serialized entry names") {
  constexpr auto ptx = ".visible .entry kernel() { ret; }\n";
  struct Scenario {
    uint32_t moduleIndex;
    std::string_view kernel;
    bool resolves;
  };
  for (const auto &[moduleIndex, kernel, resolves] :
       {Scenario{0, "kernel", true}, Scenario{1, "kernel", false},
        Scenario{0, "", false}, Scenario{0, {"a\0b", 3}, false}}) {
    CAPTURE(moduleIndex, kernel);
    Artifacts artifacts;
    mlir::MLIRContext context;
    auto module = makeCudaExecutable(context, ptx, moduleIndex, kernel);

    std::string diagnostic;
    mlir::ScopedDiagnosticHandler handler(
        &context, [&](mlir::Diagnostic &d) { diagnostic = d.str(); });
    auto result = kashi::writeCudaManifest(
        *module, artifacts.directory, {{"original", "exported", "stable"}});
    REQUIRE(artifacts.read("kernel_0.ptx") == ptx);
    auto manifest = artifacts.directory / "kernel_manifest.json";
    if (resolves) {
      REQUIRE(mlir::succeeded(result));
      REQUIRE(diagnostic.empty());
      REQUIRE(fs::exists(manifest));
      auto json = llvm::json::parse(artifacts.read("kernel_manifest.json"));
      REQUIRE(static_cast<bool>(json));
      auto *root = json->getAsObject();
      REQUIRE(root);
      auto *original = root->getObject("original");
      REQUIRE(original);
      auto *exported = original->getObject("exported");
      REQUIRE(exported);
      REQUIRE(exported->getString("stable") == "stable");
      REQUIRE(exported->getString("entry") == llvm::StringRef(kernel));
    } else {
      REQUIRE(mlir::failed(result));
      REQUIRE(diagnostic ==
              "invalid serialized CUDA module index or entry name");
      REQUIRE(!fs::exists(manifest));
    }
  }
}

TEST_CASE("CUDA manifest reports malformed serialized executable data") {
  namespace HAL = mlir::iree_compiler::IREE::HAL;
  Artifacts artifacts;
  mlir::MLIRContext context;
  auto module = makeCudaExecutable(context, ".entry kernel() {}", 0);
  auto executable = *module->getOps<HAL::ExecutableOp>().begin();
  auto binary = *executable.getOps<HAL::ExecutableBinaryOp>().begin();
  const auto data = mlir::cast<mlir::DenseIntElementsAttr>(binary.getData());
  const auto raw = data.getRawData();
  std::string expected;

  SECTION("data is not an i8 array") {
    binary.setDataAttr(mlir::Builder(&context).getI32TensorAttr({0, 1}));
    expected = "expected a byte array for the CUDA executable";
  }
  SECTION("invalid outer header magic") {
    std::string bytes(raw.begin(), raw.end());
    bytes.front() = '\0';
    binary.setDataAttr(mlir::DenseElementsAttr::getFromRawBuffer(
        data.getType(), {bytes.data(), bytes.size()}));
    expected = "invalid serialized CUDA executable header";
  }
  SECTION("valid header but out-of-bounds FlatBuffer root offset") {
    std::string bytes(raw.begin(), raw.end());
    bytes.replace(sizeof(iree_flatbuffer_file_header_t), sizeof(uint32_t),
                  sizeof(uint32_t), '\xff');
    binary.setDataAttr(mlir::DenseElementsAttr::getFromRawBuffer(
        data.getType(), {bytes.data(), bytes.size()}));
    expected = "invalid serialized CUDA executable FlatBuffer";
  }
  SECTION("image table has no PTX string") {
    auto missing = makeCudaExecutable(context, std::nullopt, 0);
    auto linked = *missing->getOps<HAL::ExecutableOp>().begin();
    auto missingBinary = *linked.getOps<HAL::ExecutableBinaryOp>().begin();
    binary.setDataAttr(missingBinary.getData());
    expected = "missing serialized CUDA PTX image";
  }

  std::string diagnostic;
  mlir::ScopedDiagnosticHandler handler(
      &context, [&](mlir::Diagnostic &d) { diagnostic = d.str(); });
  REQUIRE(
      mlir::failed(kashi::writeCudaManifest(*module, artifacts.directory, {})));
  CHECK(diagnostic == expected);
  CHECK(!fs::exists(artifacts.directory / "kernel_0.ptx"));
  CHECK(!fs::exists(artifacts.directory / "kernel_manifest.json"));
}

TEST_CASE("CUDA manifest errors identify the failed join or output") {
  Artifacts artifacts;
  mlir::MLIRContext context;
  bool duplicate = false;
  std::string expected;
  SECTION("duplicate serialized export") {
    duplicate = true;
    expected = "ambiguous serialized CUDA export: stable";
  }
  SECTION("Flow export is unmatched") {
    expected = "missing serialized CUDA export for original::exported";
  }
  SECTION("PTX destination cannot be opened") {
    REQUIRE(fs::create_directory(artifacts.directory / "kernel_0.ptx"));
    expected = "cannot open " + (artifacts.directory / "kernel_0.ptx").string();
  }
#ifdef __linux__
  SECTION("PTX destination cannot be written") {
    fs::create_symlink("/dev/full", artifacts.directory / "kernel_0.ptx");
    expected =
        "cannot write " + (artifacts.directory / "kernel_0.ptx").string();
  }
#endif
  auto module =
      makeCudaExecutable(context, ".entry kernel() {}", 0, "kernel", duplicate);
  std::string diagnostic;
  mlir::ScopedDiagnosticHandler handler(
      &context, [&](mlir::Diagnostic &d) { diagnostic = d.str(); });
  REQUIRE(mlir::failed(kashi::writeCudaManifest(
      *module, artifacts.directory, {{"original", "exported", "missing"}})));
  CHECK(diagnostic.compare(0, expected.size(), expected) == 0);
  CHECK(!fs::exists(artifacts.directory / "kernel_manifest.json"));
}

#ifndef KASHI_TEST_ROCM_CODEGEN
TEST_CASE("HIP manifests require a ROCm-enabled compiler") {
  Artifacts artifacts;
  mlir::MLIRContext context;
  auto module = makeCudaExecutable(context, ".entry kernel() {}", 0);
  std::string diagnostic;
  mlir::ScopedDiagnosticHandler handler(
      &context, [&](mlir::Diagnostic &d) { diagnostic = d.str(); });
  REQUIRE(
      mlir::failed(kashi::writeHipManifest(*module, artifacts.directory, {})));
  REQUIRE(diagnostic ==
          "embedded IREE compiler was built without ROCm support");
  REQUIRE_FALSE(fs::exists(artifacts.directory / "kernel_manifest.json"));
}
#endif

#ifdef __linux__
// Force a real write failure at the Flow snapshot stage.
TEST_CASE("Compiler artifact write errors are recoverable") {
  constexpr auto stage = "write Flow snapshot";
  Artifacts broken;
  fs::create_symlink("/dev/full", broken.directory / "flow.mlir");
  REQUIRE_THROWS_WITH(
      kashi::compileIree(fixture, {broken.directory, IreeBackend::LLVMCPU, {}}),
      Catch::Matchers::ContainsSubstring(stage));
  REQUIRE(broken.read("iree-compile.log").find(stage) != std::string::npos);
  REQUIRE(fs::exists(broken.directory / "driver.mlir"));
  Artifacts healthy;
  kashi::compileIree(fixture, {healthy.directory, IreeBackend::LLVMCPU, {}});
  REQUIRE(healthy.read("flow.mlir").find("flow.dispatch") != std::string::npos);
}

// Inspect the OS disposition rather than Python's cached signal handler.
TEST_CASE("Compiler artifact writes preserve the host signal handler") {
  struct sigaction before, after;
  REQUIRE(sigaction(SIGTERM, nullptr, &before) == 0);
  Artifacts artifacts;
  kashi::compileIree(fixture, {artifacts.directory, IreeBackend::LLVMCPU, {}});
  REQUIRE(sigaction(SIGTERM, nullptr, &after) == 0);
  REQUIRE(after.sa_flags == before.sa_flags);
  if (before.sa_flags & SA_SIGINFO) {
    REQUIRE(after.sa_sigaction == before.sa_sigaction);
  } else {
    REQUIRE(after.sa_handler == before.sa_handler);
  }
}

// An opened but unwritable log must not be presented as a diagnostic source.
TEST_CASE("Compiler errors identify an unwritable diagnostic log") {
  Artifacts artifacts;
  fs::create_symlink("/dev/full", artifacts.directory / "iree-compile.log");
  REQUIRE_THROWS_WITH(
      kashi::compileIree("module { invalid",
                         {artifacts.directory, IreeBackend::LLVMCPU, {}}),
      Catch::Matchers::ContainsSubstring(
          "parse failed; cannot write diagnostic log"));
}
#endif

TEST_CASE("Native checkpoints preserve colliding Flow export identities") {
  Artifacts split;
  kashi::IreeCompileOptions options{split.directory, IreeBackend::LLVMCPU, {}};
  SECTION("LLVM CPU") {}
#ifdef KASHI_TEST_CUDA_CODEGEN
  SECTION("CUDA") {
    options.target = IreeBackend::CUDA;
    options.cudaTarget = "sm_80";
  }
#endif
  kashi::compileIreeForTesting(twoSegments, options,
                               kashi::IreeTestPipeline::Checkpoints);
  auto flow = split.read("flow.mlir");
  auto first = flow.find("func.func @shared_kernel");
  REQUIRE(first != std::string::npos);
  REQUIRE(flow.find("func.func @shared_kernel", first + 1) !=
          std::string::npos);
  auto manifest = split.read("kernel_manifest.json");
  REQUIRE(manifest.find("kashi_kernel_0") != std::string::npos);
  REQUIRE(manifest.find("kashi_kernel_1") != std::string::npos);
  if (options.target == IreeBackend::LLVMCPU) {
    REQUIRE(fs::file_size(split.directory / cpuImageName) > 0);
    return;
  }
  auto ptx = split.read("kernel_0.ptx");
  REQUIRE(ptx.find(".entry kashi_kernel_0(") != std::string::npos);
  REQUIRE(ptx.find(".entry kashi_kernel_1(") != std::string::npos);
}

#ifdef KASHI_TEST_CUDA_CODEGEN
TEST_CASE("CUDA compilation reports manifest output failures") {
  Artifacts artifacts;
  REQUIRE(fs::create_directory(artifacts.directory / "kernel_manifest.json"));
  REQUIRE_THROWS_WITH(
      kashi::compileIree(fixture,
                         {artifacts.directory, IreeBackend::CUDA, "sm_80"}),
      Catch::Matchers::ContainsSubstring("resolve linked GPU exports failed"));
  REQUIRE(artifacts.read("iree-compile.log").find("cannot open") !=
          std::string::npos);
}
#endif

#ifdef KASHI_TEST_ROCM_CODEGEN
TEST_CASE("ROCm manifest rejects malformed binaries") {
  namespace HAL = mlir::iree_compiler::IREE::HAL;
  Artifacts artifacts;
  mlir::MLIRContext context;
  auto module = makeCudaExecutable(context, ".entry kernel() {}", 0);
  auto executable = *module->getOps<HAL::ExecutableOp>().begin();
  auto binary = *executable.getOps<HAL::ExecutableBinaryOp>().begin();
  mlir::Builder builder(&context);
  binary.setFormatAttr(builder.getStringAttr("rocm-hsaco-fb"));

  auto expected = "invalid serialized HIP executable header";
  SECTION("binary format disagrees with the serialized header") {}
  SECTION("payload is not a byte array") {
    binary.setDataAttr(builder.getI32TensorAttr({0, 1}));
    expected = "expected a byte array for the HIP executable";
  }

  std::string diagnostic;
  mlir::ScopedDiagnosticHandler handler(
      &context, [&](mlir::Diagnostic &d) { diagnostic = d.str(); });
  CHECK(
      mlir::failed(kashi::writeHipManifest(*module, artifacts.directory, {})));
  CHECK_THAT(diagnostic, Catch::Matchers::ContainsSubstring(expected));
  CHECK_FALSE(fs::exists(artifacts.directory / "kernel_manifest.json"));
}
#endif
