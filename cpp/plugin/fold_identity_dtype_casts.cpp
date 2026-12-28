#include "fold_identity_dtype_casts.h"
#include "../lib/iree_dtype_cast.h"
#include "optimization_pass.h"

#include "mlir/IR/Matchers.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"

namespace {
using namespace mlir;

// Fold data-type (dtype) conversions only when they return the input object,
// preserving both its elements and all identity/storage-sharing behavior.
struct FoldIdentityDtypeCasts final
    : kashi::OptimizationPass<FoldIdentityDtypeCasts> {
  explicit FoldIdentityDtypeCasts(std::uint64_t *applications = nullptr)
      : OptimizationPass(applications) {}
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FoldIdentityDtypeCasts)

  /// Return the registered name for the pre-partition pipeline.
  StringRef getArgument() const override {
    return "kashi-fold-identity-dtype-casts";
  }
  /// Describe which casts can be removed.
  StringRef getDescription() const override {
    return "Fold Torch dtype casts that return their input";
  }
  /// Remove proven identity casts before graph partitioning.
  /// ATen's operation schema describes to.dtype as potentially aliasing and
  /// therefore would cause a partition.
  ///
  /// copy=true must remain because allocation creates a distinct tensor whose
  /// identity and response to later mutations differ.
  void runOnOperation() override {
    namespace Torch = torch::Torch;
    getOperation().walk([&](Torch::AtenToDtypeOp cast) {
      Value input = cast.getSelf();
      auto type = dyn_cast<Torch::BaseTensorType>(input.getType());
      bool copy;
      if (!type || type != cast.getType() || !type.hasDtype() ||
          !matchPattern(cast.getCopy(), Torch::m_TorchConstantBool(&copy)) ||
          copy || !kashi::isLayoutPreservingDtypeCast(cast, type.getDtype())) {
        return;
      }
      // This overload cannot change devices. With no copy or layout change,
      // `non_blocking` is irrelevant: ATen returns self without a transfer.
      cast.getResult().replaceAllUsesWith(input);
      cast.erase();
      recordApplication();
    });
  }
};
} // namespace

std::unique_ptr<mlir::Pass>
kashi::createFoldIdentityDtypeCastsPass(std::uint64_t *applications) {
  return std::make_unique<FoldIdentityDtypeCasts>(applications);
}
