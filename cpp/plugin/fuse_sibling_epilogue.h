#ifndef KASHI_FUSE_SIBLING_EPILOGUE_H
#define KASHI_FUSE_SIBLING_EPILOGUE_H

#include <cstdint>
#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
/// Create a global optimization pass that enables dispatch fusion of a
/// reduction or matmul with elementwise operations that share its inputs.
///
/// IREE's dispatch formation starts with a root op, such as a reduction
/// or matmul, and attempts to fuse its producers and consumers. Producer
/// fusion traverses backward from the root through its operands, while
/// consumer fusion traverses forward through the uses of its results.
///
/// Siblings are operations that consume values produced by upstream
/// producers of the root, but are neither producers nor consumers of
/// the root itself. These operations are not reached by either traversal
/// from the root and may therefore be placed in separate dispatches.
///
/// This pass identifies elementwise siblings that can be merged into
/// the last op (tail) of the root's single-use elementwise consumer
/// chain. By forming a multi-result linalg.generic at the tail, the
/// pass enables subsequent IREE passes to fuse the sibling and root
/// into the same dispatch (see `mergeIntoTail` for an example).
std::unique_ptr<mlir::Pass>
createFuseSiblingEpiloguePass(std::uint64_t *applications = nullptr);
} // namespace kashi

#endif // KASHI_FUSE_SIBLING_EPILOGUE_H
