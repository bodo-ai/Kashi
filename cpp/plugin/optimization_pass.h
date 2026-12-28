#ifndef KASHI_OPTIMIZATION_PASS_H
#define KASHI_OPTIMIZATION_PASS_H

#include <cstdint>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace kashi {
/// Module pass with optional caller-owned application accounting.
/// The counter accumulates successful candidate rewrites and must outlive the
/// pass and any clones. A null counter disables accounting without allocation.
template <typename Derived>
class OptimizationPass
    : public mlir::PassWrapper<Derived, mlir::OperationPass<mlir::ModuleOp>> {
private:
  friend Derived;
  explicit OptimizationPass(std::uint64_t *applications = nullptr)
      : applications(applications) {}

protected:
  /// Record a real IR change, never merely a successful pattern match.
  void recordApplication(bool changed = true) {
    if (changed && applications) {
      ++*applications;
    }
  }

private:
  std::uint64_t *applications;
};
} // namespace kashi

#endif // KASHI_OPTIMIZATION_PASS_H
