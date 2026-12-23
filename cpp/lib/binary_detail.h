/// Helper functions for manipulating kernels as binary data
#pragma once

#include "kernel_manifest_detail.h"

#include <optional>

#include "iree/hal/utils/executable_header.h"

namespace kashi::detail {

using ExecutableBinary = mlir::iree_compiler::IREE::HAL::ExecutableBinaryOp;

/// Get an ExecutableBinaryOp as Bytes in a StringRef
inline std::optional<llvm::StringRef> binaryBytes(ExecutableBinary binary,
                                                  ManifestBackend backend) {
  auto data = mlir::dyn_cast<mlir::DenseIntElementsAttr>(binary.getData());
  if (!data || !data.getElementType().isInteger(8) || data.isSplat()) {
    binary.emitError("expected a byte array for the ")
        << backendName(backend) << " executable";
    return std::nullopt;
  }
  auto raw = data.getRawData();
  return llvm::StringRef(raw.data(), raw.size());
}

/// Extract a GPU kernel into bytes
inline std::optional<iree_const_byte_span_t>
readGpuHeader(ExecutableBinary binary, ManifestBackend backend,
              const char *identifier) {
  auto bytes = binaryBytes(binary, backend);
  if (!bytes) {
    return std::nullopt;
  }
  iree_const_byte_span_t flatbuffer{};
  auto status = iree_hal_read_executable_flatbuffer_header(
      iree_make_const_byte_span(bytes->data(), bytes->size()), false,
      identifier, &flatbuffer);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    binary.emitError("invalid serialized ")
        << backendName(backend) << " executable header";
    return std::nullopt;
  }
  return flatbuffer;
}

/// Save an ExecutableBinaryOp to disk with the next valid name
inline std::optional<std::string>
writeImage(ExecutableBinary binary, const std::filesystem::path &directory,
           size_t &nextImage, const char *suffix, llvm::StringRef bytes) {
  auto file = "kernel_" + std::to_string(nextImage++) + suffix;
  if (mlir::failed(writeFile(binary, directory / file,
                             [&](auto &out) { out << bytes; }))) {
    return std::nullopt;
  }
  return file;
}

inline bool validGpuEntry(size_t moduleIndex, size_t moduleCount,
                          llvm::StringRef name) {
  return moduleIndex < moduleCount && !name.empty() && !name.contains('\0');
}

/// Create a map of kernels to their files
inline mlir::LogicalResult
recordLocation(ExecutableBinary binary, ManifestBackend backend,
               llvm::StringMap<KernelLocation> &locations,
               llvm::StringRef stable, KernelLocation location) {
  if (stable.empty() || stable.contains('\0')) {
    return binary.emitError("invalid serialized ")
           << backendName(backend) << " export name";
  }
  if (!locations.try_emplace(stable, std::move(location)).second) {
    return binary.emitError("ambiguous serialized ")
           << backendName(backend) << " export: " << stable;
  }
  return mlir::success();
}

} // namespace kashi::detail
