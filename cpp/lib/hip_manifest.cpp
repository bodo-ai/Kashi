#include "kernel_manifest_detail.h"

#include "iree/hal/utils/executable_header.h"
#include "iree/schemas/hip_executable_def_reader.h"
#include "iree/schemas/hip_executable_def_verifier.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/MemoryBufferRef.h"

namespace kashi::detail {
using namespace mlir;
using namespace mlir::iree_compiler;

/// HIP serializes HSACO ELF images rather than PTX. Verify each export against
/// the ELF symbol table before publishing a manifest for the direct launcher.
LogicalResult extractHipBinary(IREE::HAL::ExecutableBinaryOp binary,
                               const std::filesystem::path &directory,
                               size_t &nextImage,
                               llvm::StringMap<KernelLocation> &locations) {
  auto data = dyn_cast<DenseIntElementsAttr>(binary.getData());
  if (!data || !data.getElementType().isInteger(8) || data.isSplat()) {
    return binary.emitError("expected a byte array for the HIP executable");
  }
  auto raw = data.getRawData();
  iree_const_byte_span_t flatbuffer{};
  auto status = iree_hal_read_executable_flatbuffer_header(
      iree_make_const_byte_span(raw.data(), raw.size()), false,
      iree_hal_hip_ExecutableDef_file_identifier, &flatbuffer);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return binary.emitError("invalid serialized HIP executable header");
  }
  if (iree_hal_hip_ExecutableDef_verify_as_root(flatbuffer.data,
                                                flatbuffer.data_length)) {
    return binary.emitError("invalid serialized HIP executable FlatBuffer");
  }

  auto root = iree_hal_hip_ExecutableDef_as_root(flatbuffer.data);
  auto modules = iree_hal_hip_ExecutableDef_modules(root);
  auto exports = iree_hal_hip_ExecutableDef_exports(root);
  struct Image {
    std::string file;
    llvm::DenseSet<StringRef> entries;
  };
  SmallVector<Image> images;
  for (size_t i = 0, e = iree_hal_hip_ModuleDef_vec_len(modules); i < e; ++i) {
    auto hsaco = iree_hal_hip_ModuleDef_hsaco_image(
        iree_hal_hip_ModuleDef_vec_at(modules, i));
    if (!hsaco) {
      return binary.emitError("missing serialized HIP HSACO image");
    }
    StringRef bytes(hsaco, flatbuffers_string_len(hsaco));
    auto file = "kernel_" + std::to_string(nextImage++) + ".hsaco";
    auto object = llvm::object::ObjectFile::createObjectFile(
        llvm::MemoryBufferRef(bytes, file));
    if (!object) {
      llvm::consumeError(object.takeError());
      return binary.emitError("invalid serialized HIP HSACO image");
    }
    llvm::DenseSet<StringRef> entries;
    for (const auto &symbol : (*object)->symbols()) {
      auto name = symbol.getName();
      auto type = symbol.getType();
      if (!name || !type) {
        if (!name) {
          llvm::consumeError(name.takeError());
        }
        if (!type) {
          llvm::consumeError(type.takeError());
        }
        return binary.emitError("invalid serialized HIP symbol table");
      }
      if (*type == llvm::object::SymbolRef::ST_Function) {
        entries.insert(*name);
      }
    }
    if (failed(writeFile(binary, directory / file,
                         [&](auto &out) { out << bytes; }))) {
      return failure();
    }
    images.push_back({std::move(file), std::move(entries)});
  }
  for (size_t i = 0, e = iree_hal_hip_ExportDef_vec_len(exports); i < e; ++i) {
    auto entry = iree_hal_hip_ExportDef_vec_at(exports, i);
    auto ordinal = iree_hal_hip_ExportDef_module_ordinal(entry);
    auto kernel = iree_hal_hip_ExportDef_kernel_name(entry);
    if (!kernel || ordinal >= images.size()) {
      return binary.emitError(
          "serialized HIP export has no matching HSACO entry");
    }
    StringRef name(kernel, flatbuffers_string_len(kernel));
    const auto &image = images[ordinal];
    if (!image.entries.contains(name)) {
      return binary.emitError(
          "serialized HIP export has no matching HSACO entry");
    }
    if (!locations.try_emplace(name, KernelLocation{image.file, name}).second) {
      return binary.emitError("ambiguous serialized HIP export: ") << name;
    }
  }
  return success();
}

} // namespace kashi::detail
