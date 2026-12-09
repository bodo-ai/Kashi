#pragma once

#include <filesystem>
#include <vector>

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringRef.h"

namespace kashi {

// Kernel identities are interned in the invocation's MLIR context and remain
// valid while that context lives. The Flow renaming logic is shared by CUDA
// and HIP so linked exports can be traced back to their original dispatches.
struct KernelIdentity {
  // Original Flow executable symbol, the outer manifest key.
  llvm::StringRef executable;
  // Original Flow export symbol, the key within that executable.
  llvm::StringRef exportName;
  // Link-unique name used to match serialized CUDA exports.
  llvm::StringRef stableName;
};

/// Record original Flow dispatch targets and assign link-unique export names.
/// Save flow.mlir first: FX reassembly uses the original references as
/// manifest keys. Only the in-memory IR is renamed.
mlir::FailureOr<std::vector<KernelIdentity>>
identifyCudaKernels(mlir::ModuleOp module);

/// Resolve Flow keys against CUDA exports and write the manifest and PTX.
mlir::LogicalResult
writeCudaManifest(mlir::ModuleOp module, const std::filesystem::path &directory,
                  const std::vector<KernelIdentity> &identities);

/// Resolve Flow keys against HIP exports and write the manifest and HSACO.
mlir::LogicalResult
writeHipManifest(mlir::ModuleOp module, const std::filesystem::path &directory,
                 const std::vector<KernelIdentity> &identities);

} // namespace kashi
