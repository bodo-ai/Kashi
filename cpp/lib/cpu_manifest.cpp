#include "binary_detail.h"

#include "iree/hal/local/executable_library.h"
#include "llvm/Support/DynamicLibrary.h"

namespace kashi::detail {
using namespace mlir;
using namespace mlir::iree_compiler;

/// Write the linked CPU `binary` into `directory` under the next image number.
/// Populate `locations` from the image's IREE query table, not the HAL op:
/// linking and pruning can change which exports end up in the image.
/// Return failure if the library cannot be extracted, loaded, or queried,
/// or if an export name is ambiguous.
LogicalResult extractCpuBinary(IREE::HAL::ExecutableBinaryOp binary,
                               const std::filesystem::path &directory,
                               size_t &nextImage,
                               llvm::StringMap<KernelLocation> &locations) {
  auto format = binary.getFormat();
  const char *suffix = format.starts_with("system-elf-")     ? ".so"
                       : format.starts_with("system-dylib-") ? ".dylib"
                                                             : nullptr;
  if (!suffix) {
    return binary.emitError("expected a system LLVM CPU shared library");
  }
  auto bytes = binaryBytes(binary, "CPU");
  if (!bytes) {
    return failure();
  }
  auto file = writeImage(binary, directory, nextImage, suffix, *bytes);
  if (!file) {
    return failure();
  }
  auto path = directory / *file;
  std::string error;
  auto library = llvm::sys::DynamicLibrary::getLibrary(path.c_str(), &error);
  if (!library.isValid()) {
    return binary.emitError("cannot load CPU executable: ") << error;
  }
  struct CloseLibrary {
    llvm::sys::DynamicLibrary &library;
    ~CloseLibrary() { llvm::sys::DynamicLibrary::closeLibrary(library); }
  } close{library};
  auto query = reinterpret_cast<iree_hal_executable_library_query_fn_t>(
      library.getAddressOfSymbol(IREE_HAL_EXECUTABLE_LIBRARY_EXPORT_NAME));
  if (!query) {
    return binary.emitError("CPU executable is missing its library query");
  }
  // The query result and its strings belong to the library. Intern export
  // names in the MLIR context before closing it; locations outlive this call.
  alignas(16) iree_hal_executable_environment_v0_t environment{};
  auto header = query(IREE_HAL_EXECUTABLE_LIBRARY_VERSION_LATEST, &environment);
  if (!header || !*header ||
      (*header)->version != IREE_HAL_EXECUTABLE_LIBRARY_VERSION_LATEST) {
    return binary.emitError("unsupported CPU executable library ABI");
  }
  auto *exports =
      &reinterpret_cast<const iree_hal_executable_library_v0_t *>(header)
           ->exports;
  if (exports->count &&
      (!exports->names || !exports->ptrs || !exports->attrs)) {
    return binary.emitError("CPU executable has an invalid export table");
  }
  for (uint32_t i = 0; i < exports->count; ++i) {
    if (!exports->names[i] || !exports->ptrs[i]) {
      return binary.emitError("CPU executable has an invalid export");
    }
    auto name =
        StringAttr::get(binary.getContext(), exports->names[i]).getValue();
    const auto &attrs = exports->attrs[i];
    KernelLocation location{*file, name,
                            std::vector<uint64_t>(attrs.binding_count, 1),
                            attrs.constant_count};
    if (failed(recordLocation(binary, "CPU", locations, name,
                              std::move(location)))) {
      return failure();
    }
  }
  return success();
}

} // namespace kashi::detail
