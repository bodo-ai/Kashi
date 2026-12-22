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
#include "llvm/Object/ELFTypes.h"
#include <algorithm>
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
             llvm::StringRef stable = {}) {
    FlatbufferBuilder fb;
    REQUIRE(iree_hal_hip_ExecutableDef_start_as_root(fb) == 0);
    auto image = iree_hal_hip_ModuleDef_create(fb, fb.createString(bytes));
    auto name = fb.createString("linked");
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
    CHECK(mlir::failed(kashi::detail::extractCudaBinary(
        *binary, directory, nextImage, locations)));
    CHECK(locations.empty());
    CHECK(fs::is_empty(directory));
  }
}

#ifdef KASHI_ENABLE_ROCM_CODEGEN
namespace ELF = llvm::ELF;
using Elf = llvm::object::ELF64LE;

struct Hsaco {
  Elf::Ehdr header{};
  Elf::Shdr sections[4]{};
  Elf::Sym symbols[2]{};
  char strings[18] = "\0linked\0linked.kd";

  Hsaco() {
    std::copy_n(ELF::ElfMagic, 4, header.e_ident);
    header.e_ident[ELF::EI_CLASS] = ELF::ELFCLASS64;
    header.e_ident[ELF::EI_DATA] = ELF::ELFDATA2LSB;
    header.e_ident[ELF::EI_VERSION] = ELF::EV_CURRENT;
    header.e_version = ELF::EV_CURRENT;
    header.e_type = ELF::ET_DYN;
    header.e_machine = ELF::EM_AMDGPU;
    header.e_ehsize = sizeof(header);
    header.e_shoff = offsetof(Hsaco, sections);
    header.e_shentsize = sizeof(Elf::Shdr);
    header.e_shnum = 4;
    sections[1].sh_type = ELF::SHT_PROGBITS;
    sections[2].sh_type = ELF::SHT_STRTAB;
    sections[2].sh_offset = offsetof(Hsaco, strings);
    sections[2].sh_size = sizeof(strings);
    sections[3].sh_type = ELF::SHT_DYNSYM;
    sections[3].sh_offset = offsetof(Hsaco, symbols);
    sections[3].sh_size = sizeof(symbols);
    sections[3].sh_entsize = sizeof(Elf::Sym);
    sections[3].sh_link = 2;
    symbols[1].st_name = 1;
    symbols[1].setBindingAndType(ELF::STB_GLOBAL, ELF::STT_FUNC);
    symbols[1].st_shndx = 1;
  }

  llvm::StringRef bytes() const {
    return {reinterpret_cast<const char *>(this), sizeof(*this)};
  }
};

TEST_CASE_METHOD(BinaryFixture,
                 "HIP keeps the stable export key after linking") {
  Hsaco image;
  auto binary = hip(image.bytes(), 0, "stable");
  REQUIRE(mlir::succeeded(kashi::detail::extractHipBinary(
      *binary, directory, nextImage, locations)));
  REQUIRE(locations.contains("stable"));
  CHECK(locations.at("stable").entry == "linked");
  CHECK_FALSE(locations.contains("linked"));
}

TEST_CASE_METHOD(BinaryFixture,
                 "HIP requires a visible defined AMDGPU dynamic symbol") {
  Hsaco image;
  auto &symbol = image.symbols[1];
  bool accepted = false;
  uint32_t ordinal = 0;
  auto bytes = image.bytes();
  SECTION("global function") { accepted = true; }
  SECTION("protected weak descriptor") {
    symbol.st_name = 8;
    symbol.setBindingAndType(ELF::STB_WEAK, ELF::STT_OBJECT);
    symbol.st_other = ELF::STV_PROTECTED;
    accepted = true;
  }
  SECTION("not an ELF") { bytes = "not an ELF"; }
  SECTION("truncated section table") { bytes = bytes.take_front(100); }
  SECTION("wrong architecture") { image.header.e_machine = ELF::EM_X86_64; }
  SECTION("invalid string offset") { symbol.st_name = UINT32_MAX; }
  SECTION("invalid string table") { image.sections[3].sh_link = 4; }
  SECTION("truncated symbols") { image.sections[3].sh_size = 4096; }
  SECTION("static symbols") { image.sections[3].sh_type = ELF::SHT_SYMTAB; }
  SECTION("undefined") { symbol.st_shndx = ELF::SHN_UNDEF; }
  SECTION("invalid section") { symbol.st_shndx = 4; }
  SECTION("hidden") { symbol.st_other = ELF::STV_HIDDEN; }
  SECTION("local") { symbol.setBinding(ELF::STB_LOCAL); }
  SECTION("not a descriptor") { symbol.setType(ELF::STT_OBJECT); }
  SECTION("invalid module") { ordinal = 1; }
  auto binary = hip(bytes, ordinal);
  auto result =
      kashi::detail::extractHipBinary(*binary, directory, nextImage, locations);
  INFO(diagnostic);
  REQUIRE(mlir::succeeded(result) == accepted);
  if (accepted) {
    REQUIRE(locations.contains("linked"));
    const auto &location = locations.at("linked");
    CHECK(location.bindingCount == 1);
    CHECK(location.constantWordCount == 2);
  } else {
    CHECK(locations.empty());
  }
}

#endif
} // namespace
