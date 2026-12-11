#include "kashi/kernel_manifest.h"

#include "kernel_manifest_detail.h"

#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/JSON.h"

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
    llvm::SmallDenseMap<StringAttr, StringAttr, 4> assigned;
    for (auto exportOp : executable.getOps<IREE::Flow::ExecutableExportOp>()) {
      auto originalName = exportOp.getFunctionRefAttr().getRootReference();
      auto [it, inserted] = assigned.try_emplace(originalName);
      if (inserted) {
        auto function = symbols.lookup<SymbolOpInterface>(originalName);
        if (!function) {
          return exportOp.emitError(
              "cannot resolve the exported Flow function");
        }
        do {
          llvm::SmallString<32> buffer;
          llvm::raw_svector_ostream stream(buffer);
          stream << "kashi_kernel_" << nextName++;
          it->second = StringAttr::get(module.getContext(), buffer);
        } while (!names.insert(it->second).second);
        if (failed(symbols.rename(function, it->second))) {
          return exportOp.emitError("cannot rename the exported Flow function");
        }
      }
      exportOp.setFunctionRefAttr(FlatSymbolRefAttr::get(it->second));
      // Dispatches still reference the old qualified export symbol.
      if (failed(SymbolTable::replaceAllSymbolUses(exportOp, it->second,
                                                   module))) {
        return exportOp.emitError("cannot retarget Flow dispatch references");
      }
      identities.push_back({executable.getSymName(), exportOp.getSymName(),
                            it->second.getValue()});
      exportOp.setSymNameAttr(it->second);
    }
  }
  return identities;
}

namespace {
enum class ManifestBackend { CUDA, HIP, CPU };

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
    if (!manifest.getObject(identity.executable)) {
      manifest[identity.executable] = llvm::json::Object{};
    }
    (*manifest.getObject(identity.executable))[identity.exportName] =
        llvm::json::Object{{"file", StringRef(it->second.file)},
                           {"entry", it->second.entry},
                           {"stable", identity.stableName}};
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
