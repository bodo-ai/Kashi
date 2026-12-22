/// Manage an LLVM JIT for a grid object file. This class loads the object file and provides access to its exported function.
/// We use JIT instead of a shared object because linking dynamically is platform specific and often slow.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace llvm::orc {
class LLJIT;
}

namespace kashi {
/// Initialize the LLVM target for JIT compilation.
bool initializeGridTarget();

class GridObject {
public:
  using Function = void (*)(const int64_t *, int64_t *);

  /// Load a grid object file and prepare it for execution.
  explicit GridObject(const std::filesystem::path &path);
  ~GridObject();
  /// Lookup an exported function by name. Throws if not found.
  Function lookup(const std::string &entry) const;

private:
  std::unique_ptr<llvm::orc::LLJIT> jit;
};
}
