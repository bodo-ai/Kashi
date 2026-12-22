#include "kashi/kernel_manifest.h"

#include "kernel_manifest_detail.h"

#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"

namespace kashi {
using namespace mlir;
using namespace mlir::iree_compiler;

/// Emit an artifact and report open, write, or close failures on its IR owner.
LogicalResult
detail::writeFile(OpState op, const std::filesystem::path &path,
                  llvm::function_ref<void(llvm::raw_ostream &)> write) {
  std::error_code error;
  llvm::raw_fd_ostream out(path.string(), error);
  if (error) {
    return op.emitError("cannot open ")
           << path.string() << ": " << error.message();
  }
  write(out);
  out.close();
  if (out.has_error()) {
    out.clear_error();
    return op.emitError("cannot write ") << path.string();
  }
  return success();
}

/// Keep a link-unique name for the join to the serialized entry without losing
/// the original qualified Flow symbol used by FX reassembly.
FailureOr<std::vector<KernelIdentity>> identifyKernels(ModuleOp module) {
  llvm::DenseSet<StringAttr> names;
  module.walk([&](SymbolOpInterface symbol) {
    if (auto name = symbol.getNameAttr()) {
      names.insert(name);
    }
  });
  std::vector<KernelIdentity> identities;
  // Linking and serialization can match functions and exports by name.
  // Reserve names against all original symbols, including unexported ones.
  size_t nextName = 0;
  for (auto executable : module.getOps<IREE::Flow::ExecutableOp>()) {
    auto inner = executable.getInnerModule();
    if (!inner) {
      return executable.emitError("expected a Flow executable with a body");
    }
    SymbolTable symbols(inner);
    llvm::SmallDenseMap<StringAttr, Operation *, 4> assigned;
    for (auto exportOp : executable.getOps<IREE::Flow::ExecutableExportOp>()) {
      auto originalName = exportOp.getFunctionRefAttr().getRootReference();
      auto [it, inserted] = assigned.try_emplace(originalName);
      if (inserted) {
        it->second = symbols.lookup(originalName);
        if (!it->second) {
          return exportOp.emitError(
              "cannot resolve the exported Flow function");
        }
      }
      StringAttr stable;
      do {
        llvm::SmallString<32> buffer;
        llvm::raw_svector_ostream stream(buffer);
        stream << "kashi_kernel_" << nextName++;
        stable = StringAttr::get(module.getContext(), buffer);
      } while (!names.insert(stable).second);
      identities.push_back(
          {executable.getSymName(), exportOp.getSymName(), stable.getValue()});
      if (failed(detail::readSignature(it->second, identities.back()))) {
        return failure();
      }
      if (!inserted) {
        Operation *clone = it->second->clone();
        SymbolTable::setSymbolName(clone, stable);
        symbols.insert(clone);
      } else if (failed(symbols.rename(it->second, stable))) {
        return exportOp.emitError("cannot rename the exported Flow function");
      }
      exportOp.setFunctionRefAttr(FlatSymbolRefAttr::get(stable));
      if (failed(SymbolTable::replaceAllSymbolUses(exportOp, stable, module))) {
        return exportOp.emitError("cannot retarget Flow dispatch references");
      }
      exportOp.setSymNameAttr(stable);
    }
  }
  return identities;
}

LogicalResult collectTargets(ModuleOp module,
                             const std::filesystem::path &directory,
                             IreeBackend backend,
                             llvm::MutableArrayRef<KernelIdentity> identities) {
  using Export = IREE::HAL::ExecutableExportOp;
  llvm::StringMap<Export> targets;
  for (auto executable : module.getOps<IREE::HAL::ExecutableOp>()) {
    for (auto variant : executable.getOps<IREE::HAL::ExecutableVariantOp>()) {
      for (auto op : variant.getOps<Export>()) {
        if (!targets.try_emplace(op.getSymName(), op).second) {
          return op.emitError("ambiguous HAL export: ") << op.getSymName();
        }
      }
    }
  }
  llvm::SmallVector<Export> exports;
  exports.reserve(identities.size());
  for (auto &identity : identities) {
    auto op = targets.lookup(identity.stableName);
    if (!op) {
      return module.emitError("missing HAL export for ")
             << identity.executable << "::" << identity.exportName;
    }
    if (auto size = op.getWorkgroupSize()) {
      if (size->size() != 3) {
        return op.emitError("expected three workgroup dimensions");
      }
      for (auto [i, dim] : llvm::enumerate(*size)) {
        auto value = dyn_cast<IntegerAttr>(dim);
        if (!value || !value.getValue().isStrictlyPositive() ||
            !value.getValue().isIntN(32)) {
          return op.emitError("invalid workgroup dimension");
        }
        identity.workgroupSize[i] = value.getInt();
      }
    } else if (backend != IreeBackend::LLVMCPU) {
      return op.emitError("missing GPU workgroup size");
    }
    if (auto bytes = op.getWorkgroupLocalMemory()) {
      if (bytes->isNegative() || !bytes->isIntN(32)) {
        return op.emitError("invalid workgroup local memory size");
      }
      identity.localMemory = bytes->getSExtValue();
    }
#ifdef KASHI_ENABLE_ROCM_CODEGEN
    if (backend == IreeBackend::ROCM) {
      auto inner = op->getParentOfType<IREE::HAL::ExecutableVariantOp>()
                       .getInnerModule();
      auto *function = inner ? inner.lookupSymbol(op.getSymName()) : nullptr;
      if (!function) {
        return op.emitError("missing lowered HIP function for ")
               << identity.stableName;
      }
      if (failed(detail::checkHipTarget(function, identity))) {
        return failure();
      }
    }
#endif
    exports.push_back(op);
  }
  return detail::compileGrids(module, directory, exports, identities);
}

namespace {
enum class ManifestBackend { CUDA, HIP, CPU };

llvm::json::Value gridValue(const KernelIdentity &identity) {
  if (auto *dynamic = std::get_if<DynamicGrid>(&identity.grid)) {
    return llvm::json::Object{{"file", StringRef(dynamic->file)},
                              {"entry", StringRef(dynamic->entry)},
                              {"workload_count", dynamic->workloadCount}};
  }
  auto &counts = std::get<std::array<int64_t, 3>>(identity.grid);
  return llvm::json::Array(counts);
}

LogicalResult addRecord(ModuleOp module, llvm::json::Object &manifest,
                        const KernelIdentity &identity,
                        const detail::KernelLocation &location) {
  if (identity.constantCount != location.constantCount ||
      identity.alignments.size() != location.alignments.size()) {
    return module.emitError(
               "linked binding or constant count disagrees with Stream for ")
           << identity.executable << "::" << identity.exportName;
  }
  llvm::json::Array alignments;
  for (auto [stream, target] :
       llvm::zip_equal(identity.alignments, location.alignments)) {
    if (!llvm::isPowerOf2_64(stream) || !llvm::isPowerOf2_64(target)) {
      return module.emitError("invalid binding alignment for ")
             << identity.executable << "::" << identity.exportName;
    }
    alignments.push_back(std::max(stream, target));
  }
  llvm::json::Array arguments;
  for (auto &arg : identity.arguments) {
    if (arg.access.empty()) {
      arguments.push_back(llvm::json::Object{{"scalar", StringRef(arg.kind)}});
    } else {
      llvm::json::Array shape;
      for (auto dim : arg.shape) {
        shape.push_back(dim == -1 ? llvm::json::Value(nullptr)
                                  : llvm::json::Value(dim));
      }
      arguments.push_back(llvm::json::Object{{"access", StringRef(arg.access)},
                                             {"element", StringRef(arg.kind)},
                                             {"shape", std::move(shape)}});
    }
  }
  if (!manifest.getObject(identity.executable)) {
    manifest[identity.executable] = llvm::json::Object{};
  }
  auto &exports = *manifest.getObject(identity.executable);
  if (exports.get(identity.exportName)) {
    return module.emitError("duplicate original export: ")
           << identity.executable << "::" << identity.exportName;
  }
  exports[identity.exportName] = llvm::json::Object{
      {"file", StringRef(location.file)},
      {"entry", location.entry},
      {"stable", identity.stableName},
      {"arguments", std::move(arguments)},
      {"binding_alignments", std::move(alignments)},
      {"constant_count", identity.constantCount},
      {"offset_words", llvm::json::Array(identity.offsetWords)},
      {"workgroup_size", llvm::json::Array(identity.workgroupSize)},
      {"local_memory_bytes", identity.localMemory},
      {"grid", gridValue(identity)}};
  return success();
}

/// Join original Flow exports to the linked image and entry for each backend.
LogicalResult writeManifest(ModuleOp module,
                            const std::filesystem::path &directory,
                            const std::vector<KernelIdentity> &identities,
                            ManifestBackend backend) {
  bool hip = backend == ManifestBackend::HIP;
#ifndef KASHI_ENABLE_ROCM_CODEGEN
  if (hip) {
    return module.emitError(
        "embedded IREE compiler was built without ROCm support");
  }
#endif
  llvm::StringMap<detail::KernelLocation> locations;
  size_t nextImage = 0;
  for (auto executable : module.getOps<IREE::HAL::ExecutableOp>()) {
    for (auto binary : executable.getOps<IREE::HAL::ExecutableBinaryOp>()) {
      if (backend == ManifestBackend::CUDA &&
          binary.getFormat() == "cuda-nvptx-fb" &&
          failed(detail::extractCudaBinary(binary, directory, nextImage,
                                           locations))) {
        return failure();
      }
#ifdef KASHI_ENABLE_ROCM_CODEGEN
      if (hip && binary.getFormat() == "rocm-hsaco-fb" &&
          failed(detail::extractHipBinary(binary, directory, nextImage,
                                          locations))) {
        return failure();
      }
#endif
      if (backend == ManifestBackend::CPU &&
          failed(detail::extractCpuBinary(binary, directory, nextImage,
                                          locations))) {
        return failure();
      }
    }
  }
  llvm::json::Object manifest;
  for (const auto &identity : identities) {
    auto it = locations.find(identity.stableName);
    if (it == locations.end()) {
      return module.emitError(hip ? "missing serialized HIP export for "
                              : backend == ManifestBackend::CPU
                                  ? "missing serialized CPU export for "
                                  : "missing serialized CUDA export for ")
             << identity.executable << "::" << identity.exportName;
    }
    if (failed(addRecord(module, manifest, identity, it->second))) {
      return failure();
    }
  }
  return detail::writeFile(
      module, directory / "kernel_manifest.json", [&](auto &out) {
        out << llvm::json::Value(std::move(manifest)) << '\n';
      });
}
} // namespace

/// Write CUDA kernel metadata and PTX artifacts.
LogicalResult writeCudaManifest(ModuleOp module,
                                const std::filesystem::path &directory,
                                const std::vector<KernelIdentity> &identities) {
  return writeManifest(module, directory, identities, ManifestBackend::CUDA);
}

/// Write HIP kernel metadata and HSACO artifacts.
LogicalResult writeHipManifest(ModuleOp module,
                               const std::filesystem::path &directory,
                               const std::vector<KernelIdentity> &identities) {
  return writeManifest(module, directory, identities, ManifestBackend::HIP);
}

/// Write the original Flow-to-CPU export mapping and its shared libraries.
LogicalResult writeCpuManifest(ModuleOp module,
                               const std::filesystem::path &directory,
                               const std::vector<KernelIdentity> &identities) {
  return writeManifest(module, directory, identities, ManifestBackend::CPU);
}
} // namespace kashi
