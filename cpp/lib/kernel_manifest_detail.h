#pragma once

#include <cstddef>
#include <filesystem>
#include <string>

#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

namespace kashi::detail {

struct KernelLocation {
  // Image filename relative to the artifact directory.
  std::string file;
  // Actual entry symbol, kept alive by the HAL binary or the MLIR context.
  llvm::StringRef entry;
};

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
