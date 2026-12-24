#ifndef KASHI_IREE_BOUNDARY_H
#define KASHI_IREE_BOUNDARY_H

#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/StringRef.h"

namespace kashi {
/// Recognize ATen operations explicitly retained in the driver. Pre-partition
/// transformations must use the same cuts as outlining when localizing work.
inline bool isExplicitBoundary(llvm::StringRef name) {
  namespace Torch = mlir::torch::Torch;
  return name == "torch.aten.size" || name.starts_with("torch.aten.size.") ||
         name == "torch.aten.sym_size" ||
         name.starts_with("torch.aten.sym_size.") ||
         name == "torch.aten._unsafe_view" ||
         name.starts_with("torch.aten._unsafe_view.") ||
         name == "torch.aten.unsafe_split" ||
         name.starts_with("torch.aten.unsafe_split.") ||
         name == "torch.aten.unsafe_split_with_sizes" ||
         name.starts_with("torch.aten.unsafe_split_with_sizes.") ||
         name == "torch.aten.clone" || name.starts_with("torch.aten.clone.") ||
         // Tensor lists are assembled in the driver. Torch-MLIR's cat
         // lowering needs an in-segment ListConstruct, not a list argument.
         name == Torch::AtenCatOp::getOperationName() ||
         // Copies can change devices or consume strided inputs, neither of
         // which the compiled segment ABI can represent faithfully.
         name == "torch.aten._to_copy" ||
         name.starts_with("torch.aten._to_copy.") ||
         // Custom kernels may only partially write an output buffer. Keep
         // zero initialization and the subsequent mutation on the same storage.
         name == "torch.aten.zeros" || name.starts_with("torch.aten.zeros.") ||
         name == "torch.aten.empty" || name.starts_with("torch.aten.empty.") ||
         name.starts_with("torch.aten.empty_") ||
         name == "torch.aten.new_empty" ||
         name.starts_with("torch.aten.new_empty.") ||
         name.starts_with("torch.aten.new_empty_");
}
} // namespace kashi

#endif // KASHI_IREE_BOUNDARY_H
