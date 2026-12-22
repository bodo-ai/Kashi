#include "binary_detail.h"
#include "kashi/kernel_manifest.h"

#include <algorithm>

#include "iree/schemas/hip_executable_def_reader.h"
#include "iree/schemas/hip_executable_def_verifier.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Object/ELF.h"

namespace kashi::detail {
using namespace mlir;
using namespace mlir::iree_compiler;

LogicalResult checkHipTarget(Operation *function, KernelIdentity &identity) {
  using Dialect = LLVM::LLVMDialect;
  using ROCDL = mlir::ROCDL::ROCDLDialect;
  auto kernel = dyn_cast<LLVM::LLVMFuncOp>(function);
  if (!kernel ||
      !function->hasAttrOfType<UnitAttr>(ROCDL::getKernelFuncAttrName())) {
    return function->emitError("expected a ROCDL kernel for ")
           << identity.stableName;
  }
  auto type = kernel.getFunctionType();
  size_t bindings = identity.alignments.size();
  if (!isa<LLVM::LLVMVoidType>(type.getReturnType()) || type.isVarArg() ||
      type.getNumParams() != bindings + identity.constantCount) {
    return kernel.emitError("invalid ROCDL kernel signature for ")
           << identity.stableName;
  }
  auto signature = cast<FunctionOpInterface>(function);
  for (auto [index, param] : llvm::enumerate(type.getParams())) {
    auto ptr = dyn_cast<LLVM::LLVMPointerType>(param);
    bool validType =
        index < bindings
            ? ptr && ptr.getAddressSpace() == ROCDL::kGlobalMemoryAddressSpace
            : param.isSignlessInteger(32);
    if (!validType) {
      return kernel.emitError("invalid ROCDL parameter type at index ")
             << index;
    }
    for (auto attr : signature.getArgAttrs(index)) {
      auto name = attr.getName().getValue();
      if (name == Dialect::getAlignAttrName()) {
        auto alignment = dyn_cast<IntegerAttr>(attr.getValue());
        if (!ptr || !alignment || !alignment.getValue().isStrictlyPositive() ||
            !alignment.getValue().isPowerOf2() ||
            alignment.getValue().getActiveBits() > 64) {
          return kernel.emitError("invalid ROCDL parameter alignment at index ")
                 << index;
        }
        identity.alignments[index] = std::max(
            identity.alignments[index], alignment.getValue().getZExtValue());
        continue;
      }
      bool allowed = name == Dialect::getInRegAttrName() ||
                     name == Dialect::getNoUndefAttrName() ||
                     (ptr && (name == Dialect::getNoAliasAttrName() ||
                              name == Dialect::getNonNullAttrName() ||
                              name == Dialect::getReadonlyAttrName() ||
                              name == Dialect::getWriteOnlyAttrName() ||
                              name == Dialect::getNoCaptureAttrName()));
      if (!allowed || !isa<UnitAttr>(attr.getValue())) {
        return kernel.emitError("unsupported ROCDL parameter attribute ")
               << name;
      }
    }
  }
  return success();
}

namespace {
using HipEntries = llvm::DenseSet<StringRef>;

struct HipImage {
  std::string file;
  HipEntries entries;
};

llvm::Expected<HipEntries> readHipEntries(StringRef bytes) {
  namespace ELF = llvm::ELF;
  auto elf = llvm::object::ELFFile<llvm::object::ELF64LE>::create(bytes);
  if (!elf) {
    return elf.takeError();
  }
  const auto &header = elf->getHeader();
  if (!header.checkMagic() || header.getFileClass() != ELF::ELFCLASS64 ||
      header.getDataEncoding() != ELF::ELFDATA2LSB ||
      header.e_ident[ELF::EI_VERSION] != ELF::EV_CURRENT ||
      header.e_version != ELF::EV_CURRENT || header.e_type != ELF::ET_DYN ||
      header.e_machine != ELF::EM_AMDGPU) {
    return llvm::createStringError("expected an AMDGPU shared object");
  }
  auto sections = elf->sections();
  if (!sections) {
    return sections.takeError();
  }
  HipEntries entries;
  for (const auto &section : *sections) {
    if (section.sh_type != ELF::SHT_DYNSYM) {
      continue;
    }
    auto strings = elf->getStringTableForSymtab(section, *sections);
    if (!strings) {
      return strings.takeError();
    }
    auto symbols = elf->symbols(&section);
    if (!symbols) {
      return symbols.takeError();
    }
    for (const auto &symbol : *symbols) {
      auto name = symbol.getName(*strings);
      if (!name) {
        return name.takeError();
      }
      auto binding = symbol.getBinding();
      auto visibility = symbol.getVisibility();
      if (symbol.st_shndx == ELF::SHN_UNDEF ||
          symbol.st_shndx >= sections->size() ||
          (binding != ELF::STB_GLOBAL && binding != ELF::STB_WEAK) ||
          (visibility != ELF::STV_DEFAULT &&
           visibility != ELF::STV_PROTECTED)) {
        continue;
      }
      if (symbol.getType() == ELF::STT_FUNC ||
          (symbol.getType() == ELF::STT_OBJECT && name->consume_back(".kd"))) {
        entries.insert(*name);
      }
    }
  }
  return entries;
}
} // namespace

LogicalResult extractHipBinary(IREE::HAL::ExecutableBinaryOp binary,
                               const std::filesystem::path &directory,
                               size_t &nextImage,
                               llvm::StringMap<KernelLocation> &locations) {
  auto flatbuffer =
      readGpuHeader(binary, "HIP", iree_hal_hip_ExecutableDef_file_identifier);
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
  SmallVector<HipImage> images;
  for (size_t i = 0, e = iree_hal_hip_ModuleDef_vec_len(modules); i < e; ++i) {
    auto hsaco = iree_hal_hip_ModuleDef_hsaco_image(
        iree_hal_hip_ModuleDef_vec_at(modules, i));
    if (!hsaco) {
      return binary.emitError("missing serialized HIP HSACO image");
    }
    StringRef bytes(hsaco, flatbuffers_string_len(hsaco));
    auto entries = readHipEntries(bytes);
    if (!entries) {
      return binary.emitError("invalid serialized HIP HSACO image: ")
             << llvm::toString(entries.takeError());
    }
    auto file = writeImage(binary, directory, nextImage, ".hsaco", bytes);
    if (!file) {
      return failure();
    }
    images.push_back({std::move(*file), std::move(*entries)});
  }
  for (size_t i = 0, e = iree_hal_hip_ExportDef_vec_len(exports); i < e; ++i) {
    auto entry = iree_hal_hip_ExportDef_vec_at(exports, i);
    auto ordinal = iree_hal_hip_ExportDef_module_ordinal(entry);
    auto kernel = iree_hal_hip_ExportDef_kernel_name(entry);
    auto name = kernel ? StringRef(kernel, flatbuffers_string_len(kernel))
                       : StringRef();
    if (!validGpuEntry(ordinal, images.size(), name) ||
        !images[ordinal].entries.contains(name)) {
      return binary.emitError(
                 "serialized HIP export has no matching HSACO entry: ")
             << name;
    }
    auto debug = iree_hal_hip_ExportDef_debug_info(entry);
    auto original = debug ? iree_hal_debug_ExportDef_name(debug) : nullptr;
    auto stable =
        original ? StringRef(original, flatbuffers_string_len(original)) : name;
    auto bindings = iree_hal_hip_BindingBits_vec_len(
        iree_hal_hip_ExportDef_binding_flags(entry));
    KernelLocation location{images[ordinal].file, name,
                            std::vector<uint64_t>(bindings, 1),
                            iree_hal_hip_ExportDef_constant_count(entry)};
    if (failed(recordLocation(binary, "HIP", locations, stable,
                              std::move(location)))) {
      return failure();
    }
  }
  return success();
}

} // namespace kashi::detail
