#include "kashi/kernel_manifest.h"

#include <optional>

#include "kernel_manifest_detail.h"

#include "iree/compiler/Dialect/Stream/IR/StreamOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtTypes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"

namespace kashi {
using namespace mlir;
using namespace mlir::iree_compiler;

size_t KernelIdentity::constantWordCount() const {
  size_t words = 0;
  for (const auto &argument : arguments) {
    if (auto *scalar = std::get_if<ScalarKind>(&argument)) {
      switch (*scalar) {
      case ScalarKind::I1:
      case ScalarKind::I8:
      case ScalarKind::I16:
      case ScalarKind::F16:
      case ScalarKind::BF16:
      case ScalarKind::I32:
      case ScalarKind::F32:
        ++words;
        break;
      case ScalarKind::I64:
      case ScalarKind::F64:
      case ScalarKind::Index:
        words += 2;
        break;
      }
    }
  }
  return words;
}

namespace {
std::optional<ScalarKind> scalarKind(Type type) {
  if (type.isSignlessInteger(1)) {
    return ScalarKind::I1;
  }
  if (type.isSignlessInteger(8)) {
    return ScalarKind::I8;
  }
  if (type.isSignlessInteger(16)) {
    return ScalarKind::I16;
  }
  if (type.isF16()) {
    return ScalarKind::F16;
  }
  if (type.isBF16()) {
    return ScalarKind::BF16;
  }
  if (type.isF64()) {
    return ScalarKind::F64;
  }
  if (type.isSignlessInteger(32)) {
    return ScalarKind::I32;
  }
  if (type.isF32()) {
    return ScalarKind::F32;
  }
  if (type.isSignlessInteger(64)) {
    return ScalarKind::I64;
  }
  if (type.isIndex()) {
    return ScalarKind::Index;
  }
  return std::nullopt;
}

std::optional<StringRef> elementKind(Type type) {
  if (type.isSignlessInteger(1)) {
    return "i1";
  }
  if (type.isSignlessInteger(8)) {
    return "i8";
  }
  if (type.isSignlessInteger(16)) {
    return "i16";
  }
  if (type.isSignlessInteger(32)) {
    return "i32";
  }
  if (type.isSignlessInteger(64)) {
    return "i64";
  }
  if (type.isUnsignedInteger(8)) {
    return "ui8";
  }
  if (type.isUnsignedInteger(16)) {
    return "ui16";
  }
  if (type.isUnsignedInteger(32)) {
    return "ui32";
  }
  if (type.isUnsignedInteger(64)) {
    return "ui64";
  }
  if (type.isF16()) {
    return "f16";
  }
  if (type.isBF16()) {
    return "bf16";
  }
  if (isa<Float8E4M3FNUZType>(type)) {
    return "f8E4M3FNUZ";
  }
  if (type.isF32()) {
    return "f32";
  }
  if (type.isF64()) {
    return "f64";
  }
  return std::nullopt;
}

TensorAccess tensorAccess(IREE::TensorExt::TensorAccess access) {
  using Access = IREE::TensorExt::TensorAccess;
  switch (access) {
  case Access::ReadOnly:
    return TensorAccess::ReadOnly;
  case Access::ReadWrite:
    return TensorAccess::ReadWrite;
  case Access::WriteOnly:
    return TensorAccess::WriteOnly;
  }
  llvm_unreachable("unknown tensor access");
}

LogicalResult readLayout(func::FuncOp function, KernelIdentity &identity) {
  if (function.isExternal() || function.getNumResults() != 0) {
    return function.emitError("expected a defined, void Stream function");
  }
  Block &entry = function.getBody().front();
  auto walk = function.walk([&](IREE::Stream::BindingSubspanOp span) {
    auto binding = dyn_cast<BlockArgument>(span.getBinding());
    if (!binding || binding.getOwner() != &entry ||
        !isa<IREE::Stream::BindingType>(binding.getType())) {
      span.emitError("expected a Stream binding argument");
      return WalkResult::interrupt();
    }
    if (!matchPattern(span.getByteOffset(), m_Zero())) {
      span.emitError("expected a zero Stream binding offset");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (walk.wasInterrupted()) {
    return failure();
  }

  size_t words = 0;
  size_t bindings =
      llvm::count_if(identity.arguments, [](const KernelArgument &arg) {
        return std::holds_alternative<TensorArgument>(arg);
      });
  identity.alignments.reserve(bindings);
  for (BlockArgument argument : entry.getArguments()) {
    auto attr =
        function.getArgAttr(argument.getArgNumber(), "stream.alignment");
    if (isa<IREE::Stream::BindingType>(argument.getType())) {
      uint64_t alignment = 1;
      if (attr) {
        auto integer = dyn_cast<IntegerAttr>(attr);
        if (!integer ||
            !(integer.getType().isIndex() ||
              integer.getType().isSignlessInteger(32) ||
              integer.getType().isSignlessInteger(64)) ||
            integer.getValue().isNegative() ||
            !integer.getValue().isPowerOf2()) {
          return function.emitError("invalid stream.alignment on binding ")
                 << identity.alignments.size();
        }
        alignment = integer.getInt();
      }
      identity.alignments.push_back(alignment);
    } else if (argument.getType().isSignlessInteger(32) && !attr) {
      ++words;
    } else {
      return function.emitError("unsupported Stream argument ")
             << argument.getArgNumber();
    }
  }
  if (bindings != identity.alignments.size() ||
      words != identity.constantWordCount()) {
    return function.emitError(
               "Stream layout does not match Flow signature for ")
           << identity.executable << "::" << identity.exportName;
  }
  return success();
}
} // namespace

LogicalResult detail::readSignature(Operation *function,
                                    KernelIdentity &identity) {
  auto funcOp = dyn_cast<func::FuncOp>(function);
  if (!funcOp || funcOp.isExternal() || funcOp.getNumResults() != 0) {
    return function->emitError("expected a defined, void Flow function");
  }
  identity.arguments.reserve(funcOp.getNumArguments());
  for (Type type : funcOp.getArgumentTypes()) {
    if (auto tensor = dyn_cast<IREE::TensorExt::DispatchTensorType>(type)) {
      auto bound = dyn_cast<RankedTensorType>(tensor.getBoundType());
      if (!bound) {
        return function->emitError("expected a ranked Flow dispatch tensor");
      }
      auto element = elementKind(bound.getElementType());
      if (!element) {
        return function->emitError("unsupported Flow argument type ") << type;
      }
      TensorArgument argument{*element, tensorAccess(tensor.getAccess()), {}};
      argument.shape.reserve(bound.getRank());
      for (int64_t dim : bound.getShape()) {
        argument.shape.push_back(ShapedType::isDynamic(dim) ? -1 : dim);
      }
      identity.arguments.emplace_back(std::move(argument));
    } else if (auto scalar = scalarKind(type)) {
      identity.arguments.emplace_back(*scalar);
    } else {
      return function->emitError("unsupported Flow argument type ") << type;
    }
  }
  return success();
}

LogicalResult
collectStreamLayout(ModuleOp module,
                    llvm::MutableArrayRef<KernelIdentity> identities) {
  llvm::DenseMap<StringRef, func::FuncOp> functions;
  for (const auto &identity : identities) {
    functions.try_emplace(identity.stableName);
  }
  for (auto executable : module.getOps<IREE::Stream::ExecutableOp>()) {
    auto inner = executable.getInnerModule();
    if (!inner) {
      continue;
    }
    for (auto function : inner.getOps<func::FuncOp>()) {
      auto it = functions.find(function.getSymName());
      if (it == functions.end()) {
        continue;
      }
      if (it->second) {
        return function.emitError("ambiguous Stream function ") << it->first;
      }
      it->second = function;
    }
  }
  for (auto &identity : identities) {
    auto function = functions.lookup(identity.stableName);
    if (!function) {
      return module.emitError("missing Stream function for ")
             << identity.executable << "::" << identity.exportName;
    }
    if (failed(readLayout(function, identity))) {
      return failure();
    }
  }
  return success();
}
} // namespace kashi
