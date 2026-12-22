#include "kernel_manifest_detail.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>

#include "kashi/kernel_manifest.h"
#include "lld/Common/Driver.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Host.h"

#ifdef __APPLE__
LLD_HAS_DRIVER(macho)
#else
LLD_HAS_DRIVER(elf)
#endif

namespace kashi::detail {
namespace {
using namespace mlir;
namespace HAL = mlir::iree_compiler::IREE::HAL;
namespace fs = std::filesystem;

#ifdef __APPLE__
constexpr char library[] = "grid.dylib";
#else
constexpr char library[] = "grid.so";
#endif

bool supportedCalculation(Operation &op) {
  if (isa<affine::AffineApplyOp, affine::AffineMinOp, affine::AffineMaxOp>(
          op)) {
    auto map = op.getAttrOfType<AffineMapAttr>("map").getValue();
    bool valid = true;
    for (AffineExpr expr : map.getResults()) {
      expr.walk([&](AffineExpr part) {
        if (part.getKind() == AffineExprKind::Mod ||
            part.getKind() == AffineExprKind::FloorDiv ||
            part.getKind() == AffineExprKind::CeilDiv) {
          auto rhs = cast<AffineBinaryOpExpr>(part).getRHS();
          if (auto divisor = dyn_cast<AffineConstantExpr>(rhs)) {
            valid &= divisor.getValue() > 0;
          }
        }
      });
    }
    return valid;
  }
  if (!isa<arith::ConstantOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
           arith::DivSIOp, arith::DivUIOp, arith::RemSIOp, arith::RemUIOp,
           arith::CeilDivSIOp, arith::CeilDivUIOp, arith::FloorDivSIOp,
           arith::MaxSIOp, arith::MaxUIOp, arith::MinSIOp, arith::MinUIOp,
           arith::CmpIOp, arith::SelectOp, arith::AndIOp, arith::OrIOp,
           arith::XOrIOp, arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp,
           arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp,
           arith::ExtUIOp, arith::TruncIOp>(op)) {
    return false;
  }
  Type type = op.getResult(0).getType();
  return type.isIndex() ||
         (type.isSignlessInteger() && type.getIntOrFloatBitWidth() <= 64);
}

LogicalResult cloneCalculation(ModuleOp host, HAL::ExecutableExportOp exportOp,
                               KernelIdentity &identity,
                               llvm::DenseSet<Operation *> &signedOps) {
  Block *body = exportOp.getWorkgroupCountBody();
  if (!body || !llvm::hasSingleElement(exportOp.getWorkgroupCount()) ||
      body->empty() || !body->getNumArguments() ||
      !isa<HAL::DeviceType>(body->getArgument(0).getType())) {
    return exportOp.emitError(
        "expected workgroup count with leading !hal.device");
  }
  if (!body->getArgument(0).use_empty()) {
    return exportOp.emitError("device-dependent workgroup count");
  }
  auto workloads = body->getArguments().drop_front();
  auto ret = dyn_cast<HAL::ReturnOp>(body->back());
  if (!llvm::all_of(workloads, [](Value v) { return v.getType().isIndex(); }) ||
      !ret || ret.getNumOperands() != 3 ||
      !llvm::all_of(ret.getOperandTypes(),
                    [](Type t) { return t.isIndex(); })) {
    return exportOp.emitError(
        "expected index workloads and three index grid results");
  }
  llvm::StringRef suffix = identity.stableName;
  suffix.consume_front("kashi_kernel_");
  auto entry = ("kashi_grid_" + suffix).str();
  auto b = OpBuilder::atBlockEnd(host.getBody());
  auto type = b.getFunctionType(TypeRange(workloads), ret.getOperandTypes());
  auto fn = func::FuncOp::create(b, exportOp.getLoc(), entry, type);
  auto *block = fn.addEntryBlock();
  IRMapping mapping;
  mapping.map(workloads, block->getArguments());
  b.setInsertionPointToEnd(block);
  for (Operation &op : *body) {
    if (!llvm::all_of(op.getOperands(),
                      [&](Value v) { return mapping.contains(v); })) {
      return op.emitError("external capture in workgroup count");
    }
    if (&op == ret.getOperation()) {
      auto results = llvm::map_to_vector(
          ret.getOperands(), [&](Value v) { return mapping.lookup(v); });
      func::ReturnOp::create(b, op.getLoc(), results);
    } else {
      if (!supportedCalculation(op)) {
        return op.emitOpError(
            "unsupported or unsafe workgroup count operation");
      }
      auto *cloned = b.clone(op, mapping);
      if (isa<arith::DivSIOp, arith::RemSIOp>(cloned)) {
        signedOps.insert(cloned);
      }
    }
  }
  identity.grid = DynamicGrid{library, std::move(entry), workloads.size()};
  return success();
}

Value guardOperand(Operation &op, bool affineMagnitude) {
  using Pred = arith::CmpIPredicate;
  ImplicitLocOpBuilder b(op.getLoc(), &op);
  Value lhs = op.getOperand(0);
  Value rhs = op.getOperand(1);
  Type type = rhs.getType();
  unsigned width = type.isIndex() ? 64 : type.getIntOrFloatBitWidth();
  auto constant = [&](int64_t value) -> Value {
    return b.create<arith::ConstantOp>(b.getIntegerAttr(type, value));
  };
  bool shift = isa<arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp>(op);
  Value bad;
  if (shift) {
    bad = b.create<arith::CmpIOp>(Pred::uge, rhs, constant(width));
  } else {
    bad = b.create<arith::CmpIOp>(affineMagnitude ? Pred::sle : Pred::eq, rhs,
                                  constant(0));
    if (!affineMagnitude && isa<arith::DivSIOp, arith::RemSIOp,
                                arith::CeilDivSIOp, arith::FloorDivSIOp>(op)) {
      auto min = llvm::APInt::getSignedMinValue(width).getSExtValue();
      Value atMin = b.create<arith::CmpIOp>(Pred::eq, lhs, constant(min));
      Value negOne = b.create<arith::CmpIOp>(Pred::eq, rhs, constant(-1));
      Value overflow = b.create<arith::AndIOp>(atMin, negOne);
      bad = b.create<arith::OrIOp>(bad, overflow);
    }
  }
  Value safe = b.create<arith::SelectOp>(bad, constant(shift ? 0 : 1), rhs);
  if (affineMagnitude && isa<arith::DivSIOp>(op)) {
    Value quotient = b.create<arith::DivUIOp>(lhs, safe);
    op.getResult(0).replaceAllUsesWith(quotient);
    op.erase();
  } else {
    op.setOperand(1, safe);
  }
  return bad;
}

LogicalResult guardCalculation(func::FuncOp fn,
                               const llvm::DenseSet<Operation *> &signedOps) {
  Block &body = fn.getBody().front();
  auto b = ImplicitLocOpBuilder::atBlockTerminator(fn.getLoc(), &body);
  Value invalid;
  for (Operation &op : llvm::make_early_inc_range(body.without_terminator())) {
    if (isa<arith::ArithIntegerOverflowFlagsInterface>(op)) {
      auto flags = arith::IntegerOverflowFlagsAttr::get(
          fn.getContext(), arith::IntegerOverflowFlags::none);
      op.setAttr("overflowFlags", flags);
    }
    op.removeAttr("isExact");
    op.removeAttr("nonNeg");
    if (!isa<arith::DivSIOp, arith::DivUIOp, arith::RemSIOp, arith::RemUIOp,
             arith::CeilDivSIOp, arith::CeilDivUIOp, arith::FloorDivSIOp,
             arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp>(op)) {
      continue;
    }
    if (op.getResult(0).getType().isSignlessInteger(1)) {
      return op.emitOpError("unsupported one-bit grid arithmetic");
    }
    bool affine =
        isa<arith::DivSIOp, arith::RemSIOp>(op) && !signedOps.contains(&op);
    Value bad = guardOperand(op, affine);
    invalid = invalid ? b.create<arith::OrIOp>(invalid, bad).getResult() : bad;
  }
  if (invalid) {
    Operation *ret = body.getTerminator();
    for (auto [i, value] : llvm::enumerate(ret->getOperands())) {
      Value sentinel = b.create<arith::ConstantIndexOp>(i == 0 ? -1 : 0);
      ret->setOperand(i, b.create<arith::SelectOp>(invalid, sentinel, value));
    }
  }
  return success();
}

void exposeGridABI(func::FuncOp fn) {
  auto *context = fn.getContext();
  context->loadDialect<LLVM::LLVMDialect>();
  auto ptr = LLVM::LLVMPointerType::get(context);
  auto &body = fn.getBody().front();
  auto b = ImplicitLocOpBuilder::atBlockBegin(fn.getLoc(), &body);
  auto i64 = b.getI64Type();
  auto address = [&](Value base, unsigned index) -> Value {
    LLVM::GEPArg offset(static_cast<int32_t>(index));
    return b.create<LLVM::GEPOp>(ptr, i64, base,
                                 llvm::ArrayRef<LLVM::GEPArg>(offset));
  };
  unsigned count = body.getNumArguments();
  Value workload = body.addArgument(ptr, fn.getLoc());
  Value xyz = body.addArgument(ptr, fn.getLoc());
  for (unsigned i = 0; i < count; ++i) {
    Value input = b.create<LLVM::LoadOp>(i64, address(workload, i));
    Value index = b.create<arith::IndexCastOp>(b.getIndexType(), input);
    body.getArgument(i).replaceAllUsesWith(index);
  }
  body.eraseArguments(0, count);
  auto *ret = body.getTerminator();
  b.setInsertionPoint(ret);
  for (auto [i, value] : llvm::enumerate(ret->getOperands())) {
    Value result = b.create<arith::IndexCastOp>(i64, value);
    b.create<LLVM::StoreOp>(result, address(xyz, i));
  }
  ret->setOperands(ValueRange{});
  fn.setType(b.getFunctionType({ptr, ptr}, {}));
}

LogicalResult classifyGrid(SymbolTable &symbols, KernelIdentity &identity) {
  auto &grid = std::get<DynamicGrid>(identity.grid);
  auto fn = symbols.lookup<func::FuncOp>(grid.entry);
  std::array<int64_t, 3> counts;
  auto *ret = fn.getBody().front().getTerminator();
  for (auto [i, value] : llvm::enumerate(ret->getOperands())) {
    llvm::APInt count;
    if (!matchPattern(value, m_ConstantInt(&count))) {
      exposeGridABI(fn);
      return success();
    }
    counts[i] = count.getSExtValue();
  }
  if (llvm::any_of(counts, [](int64_t n) { return n < 0 || n > UINT32_MAX; })) {
    return fn.emitError("invalid static workgroup count for ")
           << identity.executable << "::" << identity.exportName;
  }
  identity.grid = counts;
  symbols.erase(fn);
  return success();
}

#ifdef __APPLE__
std::string macOSSDK() {
  auto *pipe = popen("/usr/bin/xcrun --sdk macosx --show-sdk-path", "r");
  if (!pipe) {
    return {};
  }
  std::string path;
  char buffer[512];
  while (fgets(buffer, sizeof(buffer), pipe)) {
    path += buffer;
  }
  if (pclose(pipe) != 0) {
    return {};
  }
  return llvm::StringRef(path).rtrim().str();
}
#endif

LogicalResult linkLibrary(ModuleOp host, const fs::path &object,
                          const fs::path &output) {
#ifdef __APPLE__
  auto sdk = macOSSDK();
  if (sdk.empty() || !llvm::sys::fs::exists(sdk + "/usr/lib/libSystem.tbd")) {
    return host.emitError("cannot locate macOS SDK libSystem with xcrun");
  }
  llvm::VersionTuple version;
  llvm::Triple(llvm::sys::getProcessTriple()).getMacOSXVersion(version);
  auto target = version.getAsString();
  const char *args[] = {
      "ld64.lld",          "-dylib",    "-arch",        "arm64",
      "-platform_version", "macos",     target.c_str(), target.c_str(),
      "-syslibroot",       sdk.c_str(), "-lSystem",     "-install_name",
      "@rpath/grid.dylib", "-o",        output.c_str(), object.c_str()};
  lld::DriverDef driver{lld::Darwin, lld::macho::link};
#else
  const char *args[] = {"ld.lld", "-shared",      "--no-undefined",
                        "-o",     output.c_str(), object.c_str()};
  lld::DriverDef driver{lld::Gnu, lld::elf::link};
#endif
  std::string diagnostics;
  llvm::raw_string_ostream errors(diagnostics);
  static std::mutex mutex;
  std::lock_guard lock(mutex);
  auto result = lld::lldMain(args, llvm::nulls(), errors, {driver});
  if (result.retCode || !result.canRunAgain) {
    return host.emitError("cannot link grid library: ") << diagnostics;
  }
  return success();
}

LogicalResult emitLibrary(ModuleOp host, const fs::path &directory) {
  auto *context = host.getContext();
  registerBuiltinDialectTranslation(*context);
  registerLLVMDialectTranslation(*context);
  PassManager lowering(context);
  lowering.addPass(createArithToLLVMConversionPass({64}));
  lowering.addPass(createConvertFuncToLLVMPass({false, 64}));
  lowering.addPass(createReconcileUnrealizedCastsPass());
  if (failed(lowering.run(host))) {
    return failure();
  }
  llvm::LLVMContext llvmContext;
  auto ir = translateModuleToLLVMIR(host, llvmContext);
  if (!ir) {
    return host.emitError("cannot translate host grid module to LLVM IR");
  }
  static const bool unavailable = llvm::InitializeNativeTarget() ||
                                  llvm::InitializeNativeTargetAsmPrinter();
  if (unavailable) {
    return host.emitError("native LLVM code generation unavailable for grid");
  }
  llvm::Triple triple(llvm::sys::getProcessTriple());
  std::string error;
  auto *target = llvm::TargetRegistry::lookupTarget(triple, error);
  if (!target) {
    return host.emitError("cannot resolve host grid target: ") << error;
  }
  std::unique_ptr<llvm::TargetMachine> machine(target->createTargetMachine(
      triple, "generic", "", llvm::TargetOptions(), llvm::Reloc::PIC_));
  if (!machine) {
    return host.emitError("cannot create native grid target machine");
  }
  ir->setTargetTriple(triple);
  ir->setDataLayout(machine->createDataLayout());
  llvm::SmallString<128> path;
  int fd;
  if (auto ec = llvm::sys::fs::createUniqueFile(
          (directory / "grid-%%%%%%.o").string(), fd, path)) {
    return host.emitError("cannot open grid object: ") << ec.message();
  }
  llvm::ToolOutputFile object(path, fd);
  llvm::legacy::PassManager codegen;
  if (machine->addPassesToEmitFile(codegen, object.os(), nullptr,
                                   llvm::CodeGenFileType::ObjectFile)) {
    return host.emitError("cannot generate native grid object");
  }
  codegen.run(*ir);
  object.os().close();
  if (object.os().has_error()) {
    object.os().clear_error();
    return host.emitError("cannot write grid object");
  }
  return linkLibrary(host, path.c_str(), directory / library);
}

} // namespace

LogicalResult compileGrids(ModuleOp module, const fs::path &directory,
                           llvm::ArrayRef<HAL::ExecutableExportOp> exports,
                           llvm::MutableArrayRef<KernelIdentity> identities) {
  auto *context = module.getContext();
  context->loadDialect<func::FuncDialect, arith::ArithDialect>();
  OwningOpRef<ModuleOp> host = ModuleOp::create(module.getLoc());
  llvm::DenseSet<Operation *> signedOps;
  for (auto [exportOp, identity] : llvm::zip_equal(exports, identities)) {
    if (failed(cloneCalculation(*host, exportOp, identity, signedOps))) {
      return failure();
    }
  }
  PassManager affineLowering(context);
  affineLowering.addPass(createLowerAffinePass());
  if (failed(affineLowering.run(*host))) {
    return failure();
  }
  for (auto fn : host->getOps<func::FuncOp>()) {
    if (failed(guardCalculation(fn, signedOps))) {
      return failure();
    }
  }
  PassManager folding(context);
  folding.addPass(arith::createArithExpandOpsPass());
  folding.addPass(createCanonicalizerPass());
  if (failed(folding.run(*host))) {
    return failure();
  }
  SymbolTable symbols(*host);
  for (auto &identity : identities) {
    if (failed(classifyGrid(symbols, identity))) {
      return failure();
    }
  }
  return host->getBody()->empty() ? success() : emitLibrary(*host, directory);
}

} // namespace kashi::detail
