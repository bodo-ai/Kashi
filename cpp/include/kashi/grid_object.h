#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace llvm::orc {
class LLJIT;
}

namespace kashi {
bool initializeGridTarget();

class GridObject {
public:
  using Function = void (*)(const int64_t *, int64_t *);

  explicit GridObject(const std::filesystem::path &path);
  ~GridObject();
  Function lookup(const std::string &entry) const;

private:
  std::unique_ptr<llvm::orc::LLJIT> jit;
};
}
