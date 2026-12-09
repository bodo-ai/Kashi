#pragma once

#include <functional>
#include <optional>
#include <string>
#include <string_view>

#include "mlir/IR/BuiltinOps.h"

namespace kashi {

struct Partition {
  mlir::OwningOpRef<mlir::ModuleOp> segments;
  mlir::OwningOpRef<mlir::ModuleOp> driver;
  std::optional<std::string> sourceDevice;
};

/// Split Torch IR into a driver and compiled segments.
/// The optional schema query reports ATen aliases or writes; nullopt means
/// no known schema. Without the query, use registered Torch traits.
mlir::FailureOr<Partition> partitionTorchModule(
    mlir::ModuleOp source,
    const std::function<std::optional<bool>(std::string_view)> &schema = {});

} // namespace kashi
