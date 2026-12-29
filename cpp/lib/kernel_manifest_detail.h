#pragma once

#include "kashi/iree_compiler.h"
#include "kashi/kernel_manifest.h"

#include <cstddef>
#include <filesystem>
#include <string>

#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

namespace kashi {
/// Use Stream MLIR to determine kernel arguments and their layouts
mlir::LogicalResult
collectStreamLayout(mlir::ModuleOp module,
                    llvm::MutableArrayRef<KernelIdentity> identities);
/// Use the IREE HAL backend to determine kernel launch information such as grid
/// dimension
mlir::LogicalResult collectTargetLaunchInfo(
    mlir::ModuleOp module, const std::filesystem::path &directory,
    IreeBackend backend, llvm::MutableArrayRef<KernelIdentity> identities);
} // namespace kashi

namespace kashi::detail {

enum class ManifestBackend { CUDA, HIP, CPU };

inline llvm::StringRef backendName(ManifestBackend backend) {
  switch (backend) {
  case ManifestBackend::CUDA:
    return "CUDA";
  case ManifestBackend::HIP:
    return "HIP";
  case ManifestBackend::CPU:
    return "CPU";
  }
  llvm_unreachable("unknown manifest backend");
}

struct KernelLocation {
  // Image filename relative to the artifact directory.
  std::string file;
  // Actual entry symbol, kept alive by the HAL binary or the MLIR context.
  llvm::StringRef entry;
  // Number of buffer binding arguments
  size_t bindingCount;
  // Number of words for constant args, IREE packs them into 32 bit words.
  uint32_t constantWordCount = 0;
};

/// Read the kernel signature from the function and populate the identity.
mlir::LogicalResult readSignature(mlir::Operation *function,
                                  KernelIdentity &identity);

/// Prepare the kernel grid information for each kernel identity. This is done
/// after the HAL backend has been run and the kernel launch information is
/// available.
mlir::LogicalResult prepareGrids(
    mlir::ModuleOp module, const std::filesystem::path &directory,
    llvm::ArrayRef<mlir::iree_compiler::IREE::HAL::ExecutableExportOp> exports,
    llvm::MutableArrayRef<KernelIdentity> identities);

/// Emit an artifact and report open, write, or close failures on its IR owner.
mlir::LogicalResult
writeFile(mlir::OpState op, const std::filesystem::path &path,
          llvm::function_ref<void(llvm::raw_ostream &)> write);

/// Write the PTX images and index their entries by the stable export names.
mlir::LogicalResult
extractCudaBinary(mlir::iree_compiler::IREE::HAL::ExecutableBinaryOp binary,
                  const std::filesystem::path &directory,
                  std::size_t &nextImage,
                  llvm::StringMap<KernelLocation> &locations);

#ifdef KASHI_ENABLE_ROCM_CODEGEN
mlir::LogicalResult
extractHipBinary(mlir::iree_compiler::IREE::HAL::ExecutableBinaryOp binary,
                 const std::filesystem::path &directory, std::size_t &nextImage,
                 llvm::StringMap<KernelLocation> &locations);
#endif

/// Write the CPU shared library and index its IREE query table exports.
mlir::LogicalResult
extractCpuBinary(mlir::iree_compiler::IREE::HAL::ExecutableBinaryOp binary,
                 const std::filesystem::path &directory, std::size_t &nextImage,
                 llvm::StringMap<KernelLocation> &locations);

} // namespace kashi::detail
