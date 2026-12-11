#pragma once

#include <filesystem>
#include <vector>

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringRef.h"

namespace kashi {

// Kernel identities are interned in the invocation's MLIR context and remain
// valid while that context lives. Flow renaming lets all native backends trace
// linked exports back to their original dispatches.
struct KernelIdentity {
  // Original Flow executable symbol, the outer manifest key.
  llvm::StringRef executable;
  // Original Flow export symbol, the key within that executable.
  llvm::StringRef exportName;
  // Link-unique name used to match serialized exports.
  llvm::StringRef stableName;
};

/// Assign link-unique names to the Flow exports and functions in `module`.
/// Return their original executable/export keys and stable names, or failure
/// if the symbols cannot be resolved, renamed, or retargeted.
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

/// Extract linked CPU libraries from `module` into `directory` and write
/// kernel_manifest.json by matching `identities` against their export tables.
/// Return failure if extraction, export resolution, or writing fails.
mlir::LogicalResult
writeCpuManifest(mlir::ModuleOp module, const std::filesystem::path &directory,
                 const std::vector<KernelIdentity> &identities);

} // namespace kashi
