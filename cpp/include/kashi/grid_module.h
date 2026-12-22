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
class GridModule {
public:
  using Function = void (*)(const int64_t *, int64_t *);

  explicit GridModule(const std::filesystem::path &path);
  ~GridModule();
  /// Lookup an exported function by name. Throws if not found.
  Function lookup(const std::string &entry) const;

private:
  std::unique_ptr<llvm::orc::LLJIT> jit;
};
}
