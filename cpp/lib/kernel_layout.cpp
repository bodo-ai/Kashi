#include "kashi/kernel_manifest.h"

#include <optional>

#include "kernel_manifest_detail.h"

#include "iree/compiler/Dialect/Stream/IR/StreamOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtTypes.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/MathExtras.h"

namespace kashi {
using namespace mlir;
using namespace mlir::iree_compiler;

namespace {
std::optional<ScalarKind> scalarKind(Type type) {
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

std::optional<ElementKind> elementKind(Type type) {
  if (type.isSignlessInteger(1)) {
    return ElementKind::I1;
  }
  if (type.isSignlessInteger(8)) {
    return ElementKind::I8;
  }
  if (type.isSignlessInteger(16)) {
    return ElementKind::I16;
  }
  if (type.isSignlessInteger(32)) {
    return ElementKind::I32;
  }
  if (type.isSignlessInteger(64)) {
    return ElementKind::I64;
  }
  if (type.isUnsignedInteger(8)) {
    return ElementKind::UI8;
  }
  if (type.isUnsignedInteger(16)) {
    return ElementKind::UI16;
  }
  if (type.isUnsignedInteger(32)) {
    return ElementKind::UI32;
  }
  if (type.isUnsignedInteger(64)) {
    return ElementKind::UI64;
  }
  if (type.isF16()) {
    return ElementKind::F16;
  }
  if (type.isBF16()) {
    return ElementKind::BF16;
  }
  if (type.isF32()) {
    return ElementKind::F32;
  }
  if (type.isF64()) {
    return ElementKind::F64;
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

class OffsetProof {
public:
  explicit OffsetProof(Block &entry) : entry(entry) {}

  bool proveZero(Value value) {
    if (dependsOnWord.contains(value)) {
      return true;
    }
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      if (argument.getOwner() != &entry ||
          !value.getType().isSignlessInteger(32)) {
        return false;
      }
      dependsOnWord[value] = true;
      return true;
    }
    if (matchPattern(value, m_Zero())) {
      dependsOnWord[value] = false;
      return true;
    }
    auto result = cast<OpResult>(value);
    Operation *op = result.getOwner();
    if (isa<IREE::Util::AssumeIntOp>(op)) {
      return forward(value, op->getOperand(result.getResultNumber()));
    }
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtUIOp,
            arith::ExtSIOp, arith::TruncIOp>(op)) {
      return forward(value, op->getOperand(0));
    }
    if (!isa<arith::ShLIOp, arith::OrIOp, arith::AddIOp, arith::SubIOp,
             arith::MulIOp>(op)) {
      return false;
    }
    Value lhs = op->getOperand(0), rhs = op->getOperand(1);
    if (isa<arith::ShLIOp>(op)) {
      llvm::APInt shift;
      unsigned width = value.getType().isIndex()
                           ? 64
                           : value.getType().getIntOrFloatBitWidth();
      return matchPattern(rhs, m_ConstantInt(&shift)) && shift.ult(width) &&
             forward(value, lhs);
    }
    if (isa<arith::MulIOp>(op)) {
      if (isa_and_nonnull<arith::ConstantOp>(rhs.getDefiningOp())) {
        return forward(value, lhs);
      }
      if (isa_and_nonnull<arith::ConstantOp>(lhs.getDefiningOp())) {
        return forward(value, rhs);
      }
    }
    if (!proveZero(lhs) || !proveZero(rhs)) {
      return false;
    }
    dependsOnWord[value] =
        dependsOnWord.lookup(lhs) || dependsOnWord.lookup(rhs);
    return true;
  }

  bool isOffsetWord(BlockArgument word) const {
    return dependsOnWord.lookup(word);
  }

  LogicalResult checkUses() const {
    for (auto [value, dependent] : dependsOnWord) {
      if (!dependent) {
        continue;
      }
      for (OpOperand &use : value.getUses()) {
        Operation *owner = use.getOwner();
        if (auto span = dyn_cast<IREE::Stream::BindingSubspanOp>(owner)) {
          if (&use == &span.getByteOffsetMutable()) {
            continue;
          }
        } else if (auto assume = dyn_cast<IREE::Util::AssumeIntOp>(owner)) {
          if (dependsOnWord.lookup(assume->getResult(use.getOperandNumber()))) {
            continue;
          }
        } else if (owner->getNumResults() == 1 &&
                   dependsOnWord.lookup(owner->getResult(0))) {
          continue;
        }
        return owner->emitError(
            "Stream offset also used outside a binding offset");
      }
    }
    return success();
  }

private:
  bool forward(Value result, Value operand) {
    if (!proveZero(operand)) {
      return false;
    }
    dependsOnWord[result] = dependsOnWord.lookup(operand);
    return true;
  }

  Block &entry;
  llvm::DenseMap<Value, bool> dependsOnWord;
};

LogicalResult proveOffsets(func::FuncOp function, OffsetProof &proof) {
  Block &entry = function.getBody().front();
  auto walk = function.walk([&](IREE::Stream::BindingSubspanOp span) {
    auto binding = dyn_cast<BlockArgument>(span.getBinding());
    if (!binding || binding.getOwner() != &entry ||
        !isa<IREE::Stream::BindingType>(binding.getType())) {
      span.emitError("expected a Stream binding argument");
      return WalkResult::interrupt();
    }
    if (!proof.proveZero(span.getByteOffset())) {
      span.emitError("cannot prove a zero Stream binding offset");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return walk.wasInterrupted() ? failure() : proof.checkUses();
}

LogicalResult readLayout(func::FuncOp function, KernelIdentity &identity) {
  if (function.isExternal() || function.getNumResults() != 0) {
    return function.emitError("expected a defined, void Stream function");
  }
  Block &entry = function.getBody().front();
  OffsetProof proof(entry);
  if (failed(proveOffsets(function, proof))) {
    return failure();
  }

  size_t bindings = 0, words = 0;
  for (const auto &argument : identity.arguments) {
    if (auto *scalar = std::get_if<ScalarKind>(&argument)) {
      switch (*scalar) {
      case ScalarKind::I32:
      case ScalarKind::F32:
        ++words;
        break;
      case ScalarKind::I64:
      case ScalarKind::Index:
        words += 2;
        break;
      }
    } else {
      ++bindings;
    }
  }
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
            integer.getInt() <= 0 || !llvm::isPowerOf2_64(integer.getInt())) {
          return function.emitError("invalid stream.alignment on binding ")
                 << identity.alignments.size();
        }
        alignment = integer.getInt();
      }
      identity.alignments.push_back(alignment);
    } else if (argument.getType().isSignlessInteger(32) && !attr) {
      if (proof.isOffsetWord(argument)) {
        identity.bufferOffsetWordIndices.push_back(identity.constantWordCount);
      }
      ++identity.constantWordCount;
    } else {
      return function.emitError("unsupported Stream argument ")
             << argument.getArgNumber();
    }
  }
  if (bindings != identity.alignments.size() ||
      words + identity.bufferOffsetWordIndices.size() !=
          identity.constantWordCount) {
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

LogicalResult collectStream(ModuleOp module,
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
