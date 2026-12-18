#ifndef KASHI_FUSE_SIBLING_EPILOGUE_H
#define KASHI_FUSE_SIBLING_EPILOGUE_H

#include <memory>

namespace mlir {
class Pass;
}

namespace kashi {
std::unique_ptr<mlir::Pass> createFuseSiblingEpiloguePass();
} // namespace kashi

#endif // KASHI_FUSE_SIBLING_EPILOGUE_H
