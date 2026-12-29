#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <variant>
#include <vector>

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringRef.h"

namespace kashi {

enum class ScalarKind { I1, I8, I16, I32, I64, F16, BF16, F32, F64, Index };

enum class TensorAccess { ReadOnly, WriteOnly, ReadWrite };

struct TensorArgument {
  llvm::StringRef element;
  TensorAccess access;
  std::vector<int64_t> shape;
};

using KernelArgument = std::variant<ScalarKind, TensorArgument>;

struct DynamicGrid {
  // Symbol to compute the grid size
  std::string entry;
  // How many args to pass to the grid size function
  size_t workloadArgCount;
};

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
  // Arguments and their alignments, in order of appearance in the Flow export
  std::vector<KernelArgument> arguments;
  std::vector<uint64_t> alignments;
  /// How many words of constant data are required by the kernel
  size_t constantWordCount() const;
  std::array<int64_t, 3> workgroupSize{1, 1, 1};
  int64_t workgroupLocalMemoryBytes = 0;
  std::variant<std::array<int64_t, 3>, DynamicGrid> grid;
};

/// Assign link-unique names to the Flow exports and functions in `module`.
/// Return their original executable/export keys and stable names, or failure
/// if the symbols cannot be resolved, renamed, or retargeted.
/// Save flow.mlir first: FX reassembly uses the original references as
/// manifest keys. Only the in-memory IR is renamed.
/// Kernel arguments are extracted from the Flow ABI and the Flow export's type
/// signature.
mlir::FailureOr<std::vector<KernelIdentity>>
identifyKernels(mlir::ModuleOp module);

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
