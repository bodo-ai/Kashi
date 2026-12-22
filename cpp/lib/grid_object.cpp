#include "kashi/grid_object.h"

#include <stdexcept>

#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/TargetSelect.h"

namespace kashi {
bool initializeGridTarget() {
  static const bool available = !llvm::InitializeNativeTarget() &&
                                !llvm::InitializeNativeTargetAsmPrinter();
  return available;
}

GridObject::GridObject(const std::filesystem::path &path) {
  auto object = llvm::MemoryBuffer::getFile(path.string());
  if (!object) {
    throw std::runtime_error(object.getError().message());
  }
  if (!initializeGridTarget()) {
    throw std::runtime_error("native LLVM grid target unavailable");
  }
  auto engine = llvm::orc::LLJITBuilder()
                    .setPlatformSetUp(llvm::orc::setUpInactivePlatform)
                    .setNumCompileThreads(0)
                    .create();
  if (!engine) {
    throw std::runtime_error(llvm::toString(engine.takeError()));
  }
  jit = std::move(*engine);
  if (auto error = jit->addObjectFile(std::move(*object))) {
    throw std::runtime_error(llvm::toString(std::move(error)));
  }
}

GridObject::~GridObject() = default;

GridObject::Function GridObject::lookup(const std::string &entry) const {
  auto address = jit->lookup(entry);
  if (!address) {
    throw std::runtime_error(llvm::toString(address.takeError()));
  }
  return address->toPtr<Function>();
}
}
