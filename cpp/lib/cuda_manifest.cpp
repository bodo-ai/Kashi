#include "kernel_manifest_detail.h"

#include "iree/hal/utils/executable_header.h"
#include "iree/schemas/cuda_executable_def_reader.h"
#include "iree/schemas/cuda_executable_def_verifier.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"

namespace kashi::detail {
using namespace mlir;
using namespace mlir::iree_compiler;

namespace {
/// Recognize characters that can appear in a PTX token.
bool isPtxWordChar(char c) {
  return llvm::isAlnum(c) || c == '_' || c == '$' || c == '%' || c == '.';
}

/// Read a token, skipping comments as whitespace and keeping literals opaque.
StringRef nextPtxToken(StringRef &image) {
  while (!(image = image.ltrim()).empty()) {
    if (image.consume_front("//")) {
      image = image.split('\n').second;
      continue;
    }
    if (image.consume_front("/*")) {
      image = image.split("*/").second;
      continue;
    }
    char first = image.front();
    auto rest = image.drop_front();
    if (first == '"' || first == '\'') {
      while (!rest.empty()) {
        char c = rest.front();
        rest = rest.drop_front();
        if (c == first) {
          break;
        }
        if (c == '\\') {
          rest = rest.substr(1); // Clamp a trailing escape at EOF.
        }
      }
    } else if (isPtxWordChar(first)) {
      // Keep dotted words together so a suffix cannot look like a directive.
      rest = rest.drop_while(isPtxWordChar);
    }
    auto token = image.take_front(image.size() - rest.size());
    image = rest;
    return token;
  }
  return {};
}

/// Collect the identifiers after top-level .entry directives. The result
/// borrows names from the original, unmodified PTX image.
llvm::DenseSet<StringRef> readPtxEntries(StringRef image) {
  llvm::DenseSet<StringRef> entries;
  size_t depth = 0;
  bool expectName = false;
  for (auto token = nextPtxToken(image); !token.empty();
       token = nextPtxToken(image)) {
    if (expectName) {
      // PTX permits a single letter; _, $, and % require a following
      // identifier character. A dot or noninitial % is never part of a name.
      auto suffix = token.drop_front();
      char first = token.front();
      if ((llvm::isAlpha(first) ||
           (!suffix.empty() && StringRef("_$%").contains(first))) &&
          suffix.find_first_of(".%") == StringRef::npos) {
        entries.insert(token);
      }
    }
    if (token == "{") {
      ++depth;
    } else if (token == "}" && depth != 0) {
      --depth;
    }
    expectName = depth == 0 && token == ".entry";
  }
  return entries;
}

} // namespace

/// Extract serialized PTX images and index exported kernels.
LogicalResult extractCudaBinary(IREE::HAL::ExecutableBinaryOp binary,
                                const std::filesystem::path &directory,
                                size_t &nextImage,
                                llvm::StringMap<KernelLocation> &locations) {
  auto data = dyn_cast<DenseIntElementsAttr>(binary.getData());
  if (!data || !data.getElementType().isInteger(8) || data.isSplat()) {
    return binary.emitError("expected a byte array for the CUDA executable");
  }
  auto raw = data.getRawData();
  iree_const_byte_span_t flatbuffer{};
  auto status = iree_hal_read_executable_flatbuffer_header(
      iree_make_const_byte_span(raw.data(), raw.size()), false,
      iree_hal_cuda_ExecutableDef_file_identifier, &flatbuffer);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return binary.emitError("invalid serialized CUDA executable header");
  }
  if (iree_hal_cuda_ExecutableDef_verify_as_root(flatbuffer.data,
                                                 flatbuffer.data_length)) {
    return binary.emitError("invalid serialized CUDA executable FlatBuffer");
  }
  auto root = iree_hal_cuda_ExecutableDef_as_root(flatbuffer.data);
  auto modules = iree_hal_cuda_ExecutableDef_modules(root);
  auto exports = iree_hal_cuda_ExecutableDef_exports(root);
  struct Image {
    std::string file;
    llvm::DenseSet<StringRef> entries;
  };
  SmallVector<Image> images;
  for (size_t i = 0, e = iree_hal_cuda_ModuleDef_vec_len(modules); i < e; ++i) {
    auto ptx = iree_hal_cuda_ModuleDef_ptx_image(
        iree_hal_cuda_ModuleDef_vec_at(modules, i));
    if (!ptx) {
      return binary.emitError("missing serialized CUDA PTX image");
    }
    StringRef text(ptx, flatbuffers_string_len(ptx));
    auto file = "kernel_" + std::to_string(nextImage++) + ".ptx";
    if (failed(writeFile(binary, directory / file,
                         [&](auto &out) { out << text; }))) {
      return failure();
    }
    images.push_back({std::move(file), readPtxEntries(text)});
  }
  for (size_t i = 0, e = iree_hal_cuda_ExportDef_vec_len(exports); i < e; ++i) {
    auto entry = iree_hal_cuda_ExportDef_vec_at(exports, i);
    auto ordinal = iree_hal_cuda_ExportDef_module_ordinal(entry);
    auto exportName = iree_hal_cuda_ExportDef_export_name(entry);
    auto kernelName = iree_hal_cuda_ExportDef_kernel_name(entry);
    if (!exportName || !kernelName || ordinal >= images.size()) {
      return binary.emitError(
          "serialized CUDA export has no matching PTX entry");
    }
    const auto &image = images[ordinal];
    StringRef entryName(kernelName, flatbuffers_string_len(kernelName));
    if (!image.entries.contains(entryName)) {
      return binary.emitError(
          "serialized CUDA export has no matching PTX entry");
    }
    StringRef stableName(exportName, flatbuffers_string_len(exportName));
    if (!locations
             .try_emplace(stableName, KernelLocation{image.file, entryName})
             .second) {
      return binary.emitError("ambiguous serialized CUDA export: ")
             << stableName;
    }
  }
  return success();
}

} // namespace kashi::detail
