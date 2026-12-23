#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace llvm::orc {
class LLJIT;
}

namespace kashi {
/// JIT host grid functions on demand without a platform-specific linker step.
class GridModule {
public:
  using Function = void (*)(const int64_t *, int64_t *);

  /// Load bitcode from path or throw on module or JIT setup failure.
  explicit GridModule(const std::filesystem::path &path);
  /// Release generated code, invalidating all previously returned functions.
  ~GridModule();
  /// Resolve an exported grid function by name or throw if lookup fails.
  Function lookup(const std::string &entry) const;

private:
  std::unique_ptr<llvm::orc::LLJIT> jit;
};
} // namespace kashi
