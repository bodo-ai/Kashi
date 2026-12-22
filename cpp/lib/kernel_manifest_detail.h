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
mlir::LogicalResult
collectStream(mlir::ModuleOp module,
              llvm::MutableArrayRef<KernelIdentity> identities);

mlir::LogicalResult
collectTargets(mlir::ModuleOp module, const std::filesystem::path &directory,
               IreeBackend backend,
               llvm::MutableArrayRef<KernelIdentity> identities);
} // namespace kashi

namespace kashi::detail {

struct KernelLocation {
  // Image filename relative to the artifact directory.
  std::string file;
  // Actual entry symbol, kept alive by the HAL binary or the MLIR context.
  llvm::StringRef entry;
  std::vector<uint64_t> alignments;
  uint32_t constantCount = 0;
};

mlir::LogicalResult readSignature(mlir::Operation *function,
                                  KernelIdentity &identity);

mlir::LogicalResult compileGrids(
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
mlir::LogicalResult checkHipTarget(mlir::Operation *function,
                                   KernelIdentity &identity);

/// Write the HSACO images and index their ELF entries by stable export name.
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
