#pragma once

#include <functional>
#include <optional>
#include <string>
#include <string_view>

#include "mlir/IR/BuiltinOps.h"

namespace kashi {

struct Partition {
  mlir::ModuleOp module;
  std::optional<std::string> sourceDevice;
};

/// The optional schema query reports ATen aliases or writes; nullopt means
/// no known schema. Without the query, use registered Torch traits.
mlir::FailureOr<Partition> partitionTorchModule(
    mlir::ModuleOp source,
    const std::function<std::optional<bool>(std::string_view)> &schema = {});

} // namespace kashi
