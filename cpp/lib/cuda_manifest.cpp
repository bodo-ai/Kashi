#include "binary_detail.h"
#include "iree/schemas/cuda_executable_def_reader.h"
#include "iree/schemas/cuda_executable_def_verifier.h"
#include "llvm/ADT/SmallVector.h"

namespace kashi::detail {
using namespace mlir;
using namespace mlir::iree_compiler;

/// Extract serialized PTX images and index exported kernels.
LogicalResult extractCudaBinary(IREE::HAL::ExecutableBinaryOp binary,
                                const std::filesystem::path &directory,
                                size_t &nextImage,
                                llvm::StringMap<KernelLocation> &locations) {
  auto flatbuffer = readGpuHeader(binary, ManifestBackend::CUDA,
                                  iree_hal_cuda_ExecutableDef_file_identifier);
  if (!flatbuffer) {
    return failure();
  }
  if (iree_hal_cuda_ExecutableDef_verify_as_root(flatbuffer->data,
                                                 flatbuffer->data_length)) {
    return binary.emitError("invalid serialized CUDA executable FlatBuffer");
  }
  auto root = iree_hal_cuda_ExecutableDef_as_root(flatbuffer->data);
  auto modules = iree_hal_cuda_ExecutableDef_modules(root);
  auto exports = iree_hal_cuda_ExecutableDef_exports(root);
  SmallVector<std::string> images;
  for (size_t i = 0, e = iree_hal_cuda_ModuleDef_vec_len(modules); i < e; ++i) {
    auto ptx = iree_hal_cuda_ModuleDef_ptx_image(
        iree_hal_cuda_ModuleDef_vec_at(modules, i));
    if (!ptx) {
      return binary.emitError("missing serialized CUDA PTX image");
    }
    StringRef text(ptx, flatbuffers_string_len(ptx));
    if (text.empty() || text.contains('\0')) {
      return binary.emitError("invalid serialized CUDA PTX image");
    }
    auto file = writeImage(binary, directory, nextImage, ".ptx", text);
    if (!file) {
      return failure();
    }
    images.push_back(std::move(*file));
  }
  for (size_t i = 0, e = iree_hal_cuda_ExportDef_vec_len(exports); i < e; ++i) {
    auto entry = iree_hal_cuda_ExportDef_vec_at(exports, i);
    auto moduleIndex = iree_hal_cuda_ExportDef_module_ordinal(entry);
    auto exportName = iree_hal_cuda_ExportDef_export_name(entry);
    auto kernelName = iree_hal_cuda_ExportDef_kernel_name(entry);
    auto entryName =
        kernelName ? StringRef(kernelName, flatbuffers_string_len(kernelName))
                   : StringRef();
    if (!exportName || !validGpuEntry(moduleIndex, images.size(), entryName)) {
      return binary.emitError(
          "invalid serialized CUDA module index or entry name");
    }
    auto bindings = iree_hal_cuda_BindingBits_vec_len(
        iree_hal_cuda_ExportDef_binding_flags(entry));
    KernelLocation location{images[moduleIndex], entryName, bindings,
                            iree_hal_cuda_ExportDef_constant_count(entry)};
    StringRef stableName(exportName, flatbuffers_string_len(exportName));
    if (failed(recordLocation(binary, ManifestBackend::CUDA, locations,
                              stableName, std::move(location)))) {
      return failure();
    }
  }
  return success();
}

} // namespace kashi::detail
