#include "../lib/kernel_manifest_detail.h"

#include <filesystem>
#include <random>

#include <catch2/catch_test_macros.hpp>

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Utils/FlatbufferUtils.h"
#include "iree/schemas/cuda_executable_def_builder.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"

#ifdef KASHI_ENABLE_ROCM_CODEGEN
#include "iree/schemas/hip_executable_def_builder.h"
#include <fstream>
#include <iterator>
#endif

namespace {
namespace fs = std::filesystem;
namespace HAL = mlir::iree_compiler::IREE::HAL;
using mlir::iree_compiler::FlatbufferBuilder;
using Binary = mlir::OwningOpRef<HAL::ExecutableBinaryOp>;

struct BinaryFixture {
  fs::path directory =
      fs::temp_directory_path() /
      ("kashi-binary-" + std::to_string(std::random_device{}()));
  mlir::MLIRContext context;
  mlir::OpBuilder builder{&context};
  std::string diagnostic;
  mlir::ScopedDiagnosticHandler handler{
      &context, [&](mlir::Diagnostic &d) { diagnostic = d.str(); }};
  size_t nextImage = 0;
  llvm::StringMap<kashi::detail::KernelLocation> locations;

  BinaryFixture() {
    REQUIRE(fs::create_directory(directory));
    context.loadDialect<HAL::HALDialect>();
  }

  ~BinaryFixture() {
    std::error_code ec;
    fs::remove_all(directory, ec);
  }

  Binary cuda(llvm::StringRef text) {
    FlatbufferBuilder fb;
    REQUIRE(iree_hal_cuda_ExecutableDef_start_as_root(fb) == 0);
    auto image = iree_hal_cuda_ModuleDef_create(fb, fb.createString(text));
    auto addExport = [&](llvm::StringRef stable, uint32_t constants,
                         llvm::StringRef entry) {
      auto name = fb.createString(stable);
      auto kernel = fb.createString(entry);
      iree_hal_cuda_BindingBits_enum_t flags = 0;
      auto bindings = iree_hal_cuda_BindingBits_vec_create(fb, &flags, 1);
      iree_hal_cuda_BlockDims_t dims{64, 1, 1};
      REQUIRE(iree_hal_cuda_ExportDef_start(fb) == 0);
      REQUIRE(iree_hal_cuda_ExportDef_block_dims_add(fb, &dims) == 0);
      REQUIRE(iree_hal_cuda_ExportDef_kernel_name_add(fb, kernel) == 0);
      REQUIRE(iree_hal_cuda_ExportDef_export_name_add(fb, name) == 0);
      REQUIRE(iree_hal_cuda_ExportDef_binding_flags_add(fb, bindings) == 0);
      REQUIRE(iree_hal_cuda_ExportDef_constant_count_add(fb, constants) == 0);
      return iree_hal_cuda_ExportDef_end(fb);
    };
    auto entry = addExport("stable", 1, "linked");
    auto exports = fb.createOffsetVec({entry, addExport("b", 0, "other")});
    auto modules = fb.createOffsetVec({image});
    REQUIRE(iree_hal_cuda_ExecutableDef_modules_add(fb, modules) == 0);
    REQUIRE(iree_hal_cuda_ExecutableDef_exports_add(fb, exports) == 0);
    REQUIRE(iree_hal_cuda_ExecutableDef_end_as_root(fb) != 0);
    return Binary(HAL::ExecutableBinaryOp::create(
        builder, builder.getUnknownLoc(), "cuda",
        builder.getStringAttr("cuda-nvptx-fb"),
        fb.getHeaderPrefixedBufferAttr(
            &context, iree_hal_cuda_ExecutableDef_file_identifier, 0)));
  }

#ifdef KASHI_ENABLE_ROCM_CODEGEN
  Binary hip(llvm::StringRef bytes, uint32_t ordinal = 0,
             llvm::StringRef stable = {}, llvm::StringRef kernel = "linked") {
    FlatbufferBuilder fb;
    REQUIRE(iree_hal_hip_ExecutableDef_start_as_root(fb) == 0);
    auto image = iree_hal_hip_ModuleDef_create(fb, fb.createString(bytes));
    auto name = fb.createString(kernel);
    iree_hal_debug_ExportDef_ref_t debug = 0;
    if (!stable.empty()) {
      auto original = fb.createString(stable);
      REQUIRE(iree_hal_debug_ExportDef_start(fb) == 0);
      REQUIRE(iree_hal_debug_ExportDef_name_add(fb, original) == 0);
      debug = iree_hal_debug_ExportDef_end(fb);
      REQUIRE(debug != 0);
    }
    iree_hal_hip_BindingBits_enum_t flags = 0;
    auto bindings = iree_hal_hip_BindingBits_vec_create(fb, &flags, 1);
    iree_hal_hip_BlockDims_t dims{64, 1, 1};
    REQUIRE(iree_hal_hip_ExportDef_start(fb) == 0);
    REQUIRE(iree_hal_hip_ExportDef_block_dims_add(fb, &dims) == 0);
    REQUIRE(iree_hal_hip_ExportDef_module_ordinal_add(fb, ordinal) == 0);
    REQUIRE(iree_hal_hip_ExportDef_kernel_name_add(fb, name) == 0);
    if (debug) {
      REQUIRE(iree_hal_hip_ExportDef_debug_info_add(fb, debug) == 0);
    }
    REQUIRE(iree_hal_hip_ExportDef_binding_flags_add(fb, bindings) == 0);
    REQUIRE(iree_hal_hip_ExportDef_constant_count_add(fb, 2) == 0);
    auto entry = iree_hal_hip_ExportDef_end(fb);
    auto modules = fb.createOffsetVec({image});
    auto exports = fb.createOffsetVec({entry});
    REQUIRE(iree_hal_hip_ExecutableDef_modules_add(fb, modules) == 0);
    REQUIRE(iree_hal_hip_ExecutableDef_exports_add(fb, exports) == 0);
    REQUIRE(iree_hal_hip_ExecutableDef_end_as_root(fb) != 0);
    return Binary(HAL::ExecutableBinaryOp::create(
        builder, builder.getUnknownLoc(), "hip",
        builder.getStringAttr("rocm-hsaco-fb"),
        fb.getHeaderPrefixedBufferAttr(
            &context, iree_hal_hip_ExecutableDef_file_identifier, 0)));
  }
#endif
};

TEST_CASE_METHOD(BinaryFixture,
                 "CUDA tracks the serialized layout of each linked export") {
  auto binary = cuda(R"ptx(
    .entry other(.param .u64 .ptr .global pointer) { ret; }
    .entry linked(.param .u64 .ptr .global .align 32 pointer,
                  .param .b32 word) { ret; }
  )ptx");
  REQUIRE(mlir::succeeded(kashi::detail::extractCudaBinary(
      *binary, directory, nextImage, locations)));
  REQUIRE(locations.contains("stable"));
  REQUIRE(locations.contains("b"));
  auto &first = locations.at("stable");
  auto &second = locations.at("b");
  CHECK(first.entry == "linked");
  CHECK(first.file == second.file);
  CHECK(first.bindingCount == 1);
  CHECK(first.constantWordCount == 1);
  CHECK(second.entry == "other");
  CHECK(second.bindingCount == 1);
  CHECK(second.constantWordCount == 0);
}

TEST_CASE_METHOD(BinaryFixture, "CUDA rejects empty or truncated PTX images") {
  for (auto text : {llvm::StringRef(), llvm::StringRef("a\0b", 3)}) {
    auto binary = cuda(text);
    CHECK(mlir::failed(kashi::detail::extractCudaBinary(*binary, directory,
                                                        nextImage, locations)));
    CHECK(locations.empty());
    CHECK(fs::is_empty(directory));
  }
}

#ifdef KASHI_ENABLE_ROCM_CODEGEN
TEST_CASE_METHOD(BinaryFixture,
                 "HIP preserves opaque images and export metadata") {
  llvm::StringRef bytes("a\0b", 3);
  llvm::StringRef stable;
  SECTION("linked name only") {}
  SECTION("renamed export") { stable = "stable"; }
  auto binary = hip(bytes, 0, stable);
  REQUIRE(mlir::succeeded(kashi::detail::extractHipBinary(
      *binary, directory, nextImage, locations)));
  llvm::StringRef key = stable.empty() ? llvm::StringRef("linked") : stable;
  REQUIRE(locations.contains(key));
  CHECK(locations.size() == 1);
  const auto &location = locations.at(key);
  CHECK(location.entry == "linked");
  CHECK(location.bindingCount == 1);
  CHECK(location.constantWordCount == 2);
  std::ifstream image(directory / location.file, std::ios::binary);
  std::string contents(std::istreambuf_iterator<char>{image}, {});
  CHECK(contents == bytes.str());
}

TEST_CASE_METHOD(BinaryFixture, "HIP rejects incomplete serialized exports") {
  llvm::StringRef bytes = "image";
  llvm::StringRef name = "linked";
  uint32_t ordinal = 0;
  SECTION("empty image") { bytes = ""; }
  SECTION("invalid module") { ordinal = 1; }
  SECTION("empty entry") { name = ""; }
  SECTION("embedded null") { name = llvm::StringRef("a\0b", 3); }
  auto binary = hip(bytes, ordinal, "stable", name);
  CHECK(mlir::failed(kashi::detail::extractHipBinary(*binary, directory,
                                                     nextImage, locations)));
  CHECK(locations.empty());
}
#endif
} // namespace
