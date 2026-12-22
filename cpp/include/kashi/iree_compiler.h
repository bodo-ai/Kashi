#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace kashi {

struct UnsupportedPartition : std::runtime_error {
  using std::runtime_error::runtime_error;
};

enum class IreeBackend { CUDA, ROCM, VMVX, LLVMCPU };

std::optional<IreeBackend> parseIreeBackend(std::string_view target);

struct IreeCompileOptions {
  std::filesystem::path artifactDir;
  // An unrecognized caller target is reported in the compilation log.
  std::optional<IreeBackend> target;
  std::optional<std::string> cudaTarget;
  std::function<std::optional<bool>(std::string_view)> schema;
  // Required for nonempty ROCm partitions; invalid for other backends.
  std::optional<std::string> rocmTarget;
  // Emit per-rewrite totals for the Python compilation-completion report.
  bool collectOptimizationCounts = false;
};

std::optional<std::string> compileIree(const std::string &assembly,
                                       const IreeCompileOptions &options);

enum class IreeTestPipeline { Checkpoints, FailAtFlow };

void compileIreeForTesting(const std::string &assembly,
                           const IreeCompileOptions &options,
                           IreeTestPipeline pipeline);

} // namespace kashi
