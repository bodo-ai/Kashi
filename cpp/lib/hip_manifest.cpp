#include "binary_detail.h"

#include "iree/schemas/hip_executable_def_reader.h"
#include "iree/schemas/hip_executable_def_verifier.h"
#include "llvm/ADT/SmallVector.h"

namespace kashi::detail {
using namespace mlir;
using namespace mlir::iree_compiler;

LogicalResult extractHipBinary(IREE::HAL::ExecutableBinaryOp binary,
                               const std::filesystem::path &directory,
                               size_t &nextImage,
                               llvm::StringMap<KernelLocation> &locations) {
  auto flatbuffer = readGpuHeader(binary, ManifestBackend::HIP,
                                  iree_hal_hip_ExecutableDef_file_identifier);
  if (!flatbuffer) {
    return failure();
  }
  if (iree_hal_hip_ExecutableDef_verify_as_root(flatbuffer->data,
                                                flatbuffer->data_length)) {
    return binary.emitError("invalid serialized HIP executable FlatBuffer");
  }
  auto root = iree_hal_hip_ExecutableDef_as_root(flatbuffer->data);
  auto modules = iree_hal_hip_ExecutableDef_modules(root);
  auto exports = iree_hal_hip_ExecutableDef_exports(root);
  SmallVector<std::string> images;
  for (size_t i = 0, e = iree_hal_hip_ModuleDef_vec_len(modules); i < e; ++i) {
    auto hsaco = iree_hal_hip_ModuleDef_hsaco_image(
        iree_hal_hip_ModuleDef_vec_at(modules, i));
    if (!hsaco || !flatbuffers_string_len(hsaco)) {
      return binary.emitError("missing serialized HIP HSACO image");
    }
    StringRef bytes(hsaco, flatbuffers_string_len(hsaco));
    auto file = writeImage(binary, directory, nextImage, ".hsaco", bytes);
    if (!file) {
      return failure();
    }
    images.push_back(std::move(*file));
  }
  for (size_t i = 0, e = iree_hal_hip_ExportDef_vec_len(exports); i < e; ++i) {
    auto entry = iree_hal_hip_ExportDef_vec_at(exports, i);
    auto moduleIndex = iree_hal_hip_ExportDef_module_ordinal(entry);
    auto kernel = iree_hal_hip_ExportDef_kernel_name(entry);
    auto name = kernel ? StringRef(kernel, flatbuffers_string_len(kernel))
                       : StringRef();
    if (!validGpuEntry(moduleIndex, images.size(), name)) {
      return binary.emitError(
          "invalid serialized HIP module index or entry name");
    }
    auto debug = iree_hal_hip_ExportDef_debug_info(entry);
    auto original = debug ? iree_hal_debug_ExportDef_name(debug) : nullptr;
    auto stable =
        original ? StringRef(original, flatbuffers_string_len(original)) : name;
    auto bindings = iree_hal_hip_BindingBits_vec_len(
        iree_hal_hip_ExportDef_binding_flags(entry));
    KernelLocation location{images[moduleIndex], name, bindings,
                            iree_hal_hip_ExportDef_constant_count(entry)};
    if (failed(recordLocation(binary, ManifestBackend::HIP, locations, stable,
                              std::move(location)))) {
      return failure();
    }
  }
  return success();
}

} // namespace kashi::detail
