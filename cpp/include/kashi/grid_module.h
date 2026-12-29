#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace llvm::orc {
class LLJIT;
}

namespace kashi {
/// JIT grid functions on demand.
class GridModule {
public:
  /// This signature is enforced by exposeGridABI. It reads an array of int64_t
  /// workload values and writes an array of (x, y, z) int64_t grid sizes.
  using Function = void (*)(const int64_t *, int64_t *);

  /// Load bitcode from path
  explicit GridModule(const std::filesystem::path &path);
  /// Release generated code
  ~GridModule();
  /// Resolve an exported grid function by name
  Function lookup(const std::string &entry) const;

private:
  std::unique_ptr<llvm::orc::LLJIT> jit;
};
} // namespace kashi
