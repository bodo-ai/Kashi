#include "binary_detail.h"
#include "iree/schemas/cuda_executable_def_reader.h"
#include "iree/schemas/cuda_executable_def_verifier.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MathExtras.h"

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

bool isPtxIdentifier(StringRef token) {
  if (token.empty()) {
    return false;
  }
  auto suffix = token.drop_front();
  char first = token.front();
  return (llvm::isAlpha(first) ||
          (!suffix.empty() && StringRef("_$%").contains(first))) &&
         suffix.find_first_of(".%") == StringRef::npos;
}

using PtxEntries = llvm::DenseMap<StringRef, StringRef>;

struct PtxImage {
  std::string file;
  PtxEntries entries;
};

PtxEntries readPtxEntries(StringRef image) {
  PtxEntries entries;
  size_t depth = 0;
  StringRef name;
  StringRef signature;
  for (auto token = nextPtxToken(image); !token.empty();
       token = nextPtxToken(image)) {
    if (token == "{") {
      if (depth++ == 0 && !name.empty()) {
        signature = signature.take_front(token.data() - signature.data());
      }
    } else if (token == "}" && depth) {
      if (--depth == 0 && !name.empty()) {
        auto [it, inserted] = entries.try_emplace(name, signature);
        if (!inserted) {
          it->second = {};
        }
        name = {};
      }
    } else if (!depth && token == ".entry") {
      name = nextPtxToken(image);
      if (!isPtxIdentifier(name)) {
        name = {};
      }
      signature = image;
    } else if (!depth && (token == ";" || token == ".func")) {
      name = {};
    }
  }
  return entries;
}

LogicalResult readParameters(StringRef signature, size_t bindings,
                             KernelLocation &location) {
  if (nextPtxToken(signature) != "(") {
    return failure();
  }
  llvm::SmallDenseSet<StringRef, 8> names;
  for (size_t i = 0; i < bindings + location.constantCount; ++i) {
    if ((i && nextPtxToken(signature) != ",") ||
        nextPtxToken(signature) != ".param") {
      return failure();
    }
    StringRef name;
    if (i < bindings) {
      if (nextPtxToken(signature) != ".u64" ||
          nextPtxToken(signature) != ".ptr" ||
          nextPtxToken(signature) != ".global") {
        return failure();
      }
      uint64_t alignment = 1;
      name = nextPtxToken(signature);
      if (name == ".align") {
        if (nextPtxToken(signature).getAsInteger(10, alignment) ||
            !llvm::isPowerOf2_64(alignment)) {
          return failure();
        }
        name = nextPtxToken(signature);
      }
      location.alignments.push_back(alignment);
    } else {
      if (nextPtxToken(signature) != ".b32") {
        return failure();
      }
      name = nextPtxToken(signature);
    }
    if (!isPtxIdentifier(name) || !names.insert(name).second) {
      return failure();
    }
  }
  if (nextPtxToken(signature) != ")") {
    return failure();
  }
  auto token = nextPtxToken(signature);
  return success(token.empty() || token == ".maxntid" || token == ".reqntid" ||
                 token == ".maxnreg" || token == ".minnctapersm" ||
                 token == ".reqnctapercluster" || token == ".explicitcluster");
}

} // namespace

/// Extract serialized PTX images and index exported kernels.
LogicalResult extractCudaBinary(IREE::HAL::ExecutableBinaryOp binary,
                                const std::filesystem::path &directory,
                                size_t &nextImage,
                                llvm::StringMap<KernelLocation> &locations) {
  auto flatbuffer = readGpuHeader(binary, "CUDA",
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
  SmallVector<PtxImage> images;
  for (size_t i = 0, e = iree_hal_cuda_ModuleDef_vec_len(modules); i < e; ++i) {
    auto ptx = iree_hal_cuda_ModuleDef_ptx_image(
        iree_hal_cuda_ModuleDef_vec_at(modules, i));
    if (!ptx) {
      return binary.emitError("missing serialized CUDA PTX image");
    }
    StringRef text(ptx, flatbuffers_string_len(ptx));
    if (text.contains('\0')) {
      return binary.emitError("invalid serialized CUDA PTX image");
    }
    auto file = writeImage(binary, directory, nextImage, ".ptx", text);
    if (!file) {
      return failure();
    }
    images.push_back({std::move(*file), readPtxEntries(text)});
  }
  for (size_t i = 0, e = iree_hal_cuda_ExportDef_vec_len(exports); i < e; ++i) {
    auto entry = iree_hal_cuda_ExportDef_vec_at(exports, i);
    auto ordinal = iree_hal_cuda_ExportDef_module_ordinal(entry);
    auto exportName = iree_hal_cuda_ExportDef_export_name(entry);
    auto kernelName = iree_hal_cuda_ExportDef_kernel_name(entry);
    auto entryName =
        kernelName ? StringRef(kernelName, flatbuffers_string_len(kernelName))
                   : StringRef();
    if (!exportName || !validGpuEntry(ordinal, images.size(), entryName)) {
      return binary.emitError(
          "serialized CUDA export has no matching PTX entry");
    }
    const auto &image = images[ordinal];
    auto signature = image.entries.lookup(entryName);
    if (signature.empty()) {
      return binary.emitError(
          "serialized CUDA export has no matching PTX entry");
    }
    auto bindings = iree_hal_cuda_BindingBits_vec_len(
        iree_hal_cuda_ExportDef_binding_flags(entry));
    KernelLocation location{image.file,
                            entryName,
                            {},
                            iree_hal_cuda_ExportDef_constant_count(entry)};
    if (failed(readParameters(signature, bindings, location))) {
      return binary.emitError("invalid CUDA PTX parameters for ") << entryName;
    }
    StringRef stableName(exportName, flatbuffers_string_len(exportName));
    if (failed(recordLocation(binary, "CUDA", locations, stableName,
                              std::move(location)))) {
      return failure();
    }
  }
  return success();
}

} // namespace kashi::detail
