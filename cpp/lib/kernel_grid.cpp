#include "kernel_manifest_detail.h"

#include <array>
#include <cstdint>
#include <filesystem>

#include "kashi/kernel_manifest.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"

namespace kashi::detail {
namespace {
using namespace mlir;
namespace HAL = mlir::iree_compiler::IREE::HAL;
namespace fs = std::filesystem;

constexpr char gridBitcode[] = "grid.bc";

/// Extract IREE's workgroup size calculation into a standalone function we can
/// call
LogicalResult extractGridFunction(ModuleOp host,
                                  HAL::ExecutableExportOp exportOp,
                                  KernelIdentity &identity) {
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
      if (op.getNumRegions() || !isMemoryEffectFree(&op)) {
        return op.emitOpError(
            "expected a side-effect-free grid operation without regions");
      }
      b.clone(op, mapping);
    }
  }
  identity.grid = DynamicGrid{gridBitcode, std::move(entry), workloads.size()};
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

/// Grids can be static or dynamic. If the grid is static, we can remove the
/// grid function and replace it with the static counts. If the grid is dynamic,
/// we leave the function in place and expose the ABI so that it can be called
/// from the host.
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

LogicalResult emitGridBitcode(ModuleOp host, const fs::path &directory) {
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
  return writeFile(host, directory / gridBitcode,
                   [&](auto &out) { llvm::WriteBitcodeToFile(*ir, out); });
}

} // namespace

LogicalResult prepareGrids(ModuleOp module, const fs::path &directory,
                           llvm::ArrayRef<HAL::ExecutableExportOp> exports,
                           llvm::MutableArrayRef<KernelIdentity> identities) {
  auto *context = module.getContext();
  context->loadDialect<func::FuncDialect, arith::ArithDialect>();
  OwningOpRef<ModuleOp> host = ModuleOp::create(module.getLoc());
  for (auto [exportOp, identity] : llvm::zip_equal(exports, identities)) {
    if (failed(extractGridFunction(*host, exportOp, identity))) {
      return failure();
    }
  }
  PassManager folding(context);
  folding.addPass(createLowerAffinePass());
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
  return host->getBody()->empty() ? success()
                                  : emitGridBitcode(*host, directory);
}

} // namespace kashi::detail
