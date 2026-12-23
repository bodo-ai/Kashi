#include "kashi/grid_module.h"

#include <stdexcept>

#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/TargetSelect.h"

namespace kashi {
GridModule::GridModule(const std::filesystem::path &path) {
  auto buffer = llvm::MemoryBuffer::getFile(path.string());
  if (!buffer) {
    throw std::runtime_error(buffer.getError().message());
  }
  auto context = std::make_unique<llvm::LLVMContext>();
  auto module = llvm::parseBitcodeFile((*buffer)->getMemBufferRef(), *context);
  if (!module) {
    throw std::runtime_error(llvm::toString(module.takeError()));
  }
  static const bool available = !llvm::InitializeNativeTarget() &&
                                !llvm::InitializeNativeTargetAsmPrinter();
  if (!available) {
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
  (*module)->setTargetTriple(jit->getTargetTriple());
  (*module)->setDataLayout(jit->getDataLayout());
  llvm::orc::ThreadSafeModule grid(std::move(*module), std::move(context));
  if (auto error = jit->addIRModule(std::move(grid))) {
    throw std::runtime_error(llvm::toString(std::move(error)));
  }
}

GridModule::~GridModule() = default;

GridModule::Function GridModule::lookup(const std::string &entry) const {
  auto address = jit->lookup(entry);
  if (!address) {
    throw std::runtime_error(llvm::toString(address.takeError()));
  }
  return address->toPtr<Function>();
}
} // namespace kashi
