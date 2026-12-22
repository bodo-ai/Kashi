// Partitions a FX graph into segments for compilation with IREE.
//
// A segment is one computation compiled by IREE. The Python driver calls these
// segments and executes operations left between them in their original order.
// A boundary ends a compiled run, keeping storage-sensitive work in PyTorch.
// In particular, aliases are tensors sharing storage: writing through one must
// remain visible when reading another. Treating an alias as an independent
// tensor at a segment boundary could silently hide those writes.
//
// The segment calling convention (the dense ABI) carries tensor shapes and
// element types, but not arbitrary strides describing gaps or reordered axes
// in storage. The dtype and view exceptions below must preserve both this
// layout constraint and the driver's observable shared-storage behavior.
//
// Complete algorithm, boundary rules, and layout/storage constraints:
// [Partitioning Torch graphs](../../specs/partitioning.md).

#include "kashi/iree_partition.h"
#include "iree_dtype_cast.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include <utility>

namespace kashi {
namespace {
using namespace mlir;
namespace Torch = torch::Torch;

struct Segment {
  SmallVector<Operation *> ops;
  SmallVector<Value> inputs;
  SmallVector<Value> outputs;
  func::FuncOp function;
};

using ConstantOps = llvm::SmallSetVector<Operation *, 8>;

struct PartitionPlan {
  // Keep empty runs: each driver boundary ends a run, and its original index
  // determines the segment symbol even if some runs are not outlined.
  SmallVector<Segment> segments;
  llvm::DenseMap<Operation *, size_t> membership;
  ConstantOps constants;
  llvm::DenseSet<Operation *> boundaries;
  std::optional<std::string> sourceDevice;
};

/// Return whether the Python driver can transport this type across a segment.
bool supportsBoundaryType(Type type) {
  return isa<Torch::BaseTensorType, Torch::ListType, Torch::IntType>(type);
}

/// Recognize opaque Torch operations assigned to the driver.
bool isCustomOp(Operation &op) {
  return op.getName().getStringRef() == Torch::OperatorOp::getOperationName();
}

/// Detect tensors nested inside Torch container types.
bool containsTensor(Type type) {
  if (isa<Torch::BaseTensorType>(type)) {
    return true;
  }
  if (auto list = dyn_cast<Torch::ListType>(type)) {
    return containsTensor(list.getContainedType());
  }
  return false;
}

/// Detect integers nested inside Torch container types.
bool containsInt(Type type) {
  if (isa<Torch::IntType>(type)) {
    return true;
  }
  if (auto list = dyn_cast<Torch::ListType>(type)) {
    return containsInt(list.getContainedType());
  }
  return false;
}

/// Identify list operations that must remain in the driver.
bool isDriverList(Operation &op, const PartitionPlan &plan) {
  StringRef name = op.getName().getStringRef();
  if (name == Torch::PrimListConstructOp::getOperationName()) {
    auto list = dyn_cast<Torch::ListType>(op.getResult(0).getType());
    if (!list) {
      return false;
    }
    Type element = list.getContainedType();
    return containsTensor(element) ||
           (containsInt(element) &&
            !llvm::all_of(op.getOperands(), [&](Value value) {
              return plan.constants.contains(value.getDefiningOp());
            }));
  }
  if (name == Torch::PrimListUnpackOp::getOperationName()) {
    auto list = dyn_cast<Torch::ListType>(op.getOperand(0).getType());
    return list && (containsTensor(list.getContainedType()) ||
                    !plan.constants.contains(op.getOperand(0).getDefiningOp()));
  }
  return false;
}

/// Recognize ATen operations explicitly retained in the driver.
bool isExplicitBoundary(StringRef name) {
  return name == "torch.aten.size" || name.starts_with("torch.aten.size.") ||
         name == "torch.aten.sym_size" ||
         name.starts_with("torch.aten.sym_size.") ||
         name == "torch.aten._unsafe_view" ||
         name.starts_with("torch.aten._unsafe_view.") ||
         name == "torch.aten.unsafe_split" ||
         name.starts_with("torch.aten.unsafe_split.") ||
         name == "torch.aten.unsafe_split_with_sizes" ||
         name.starts_with("torch.aten.unsafe_split_with_sizes.") ||
         name == "torch.aten.clone" || name.starts_with("torch.aten.clone.") ||
         // Tensor lists are assembled in the driver. Torch-MLIR's cat
         // lowering needs an in-segment ListConstruct, not a list argument.
         name == Torch::AtenCatOp::getOperationName() ||
         // Copies can change devices or consume strided inputs, neither of
         // which the compiled segment ABI can represent faithfully.
         name == "torch.aten._to_copy" ||
         name.starts_with("torch.aten._to_copy.") ||
         // Custom kernels may only partially write an output buffer. Keep
         // zero initialization and the subsequent mutation on the same storage.
         name == "torch.aten.zeros" || name.starts_with("torch.aten.zeros.") ||
         name == "torch.aten.empty" || name.starts_with("torch.aten.empty.") ||
         name.starts_with("torch.aten.empty_") ||
         name == "torch.aten.new_empty" ||
         name.starts_with("torch.aten.new_empty.") ||
         name.starts_with("torch.aten.new_empty_");
}

/// Recognize a dtype change that must produce storage separate from its input.
/// Generally, real dtype changes like float to int get new storage.
/// Casts to the same dtype with copy=false don't get new storage.
/// Layout changes also generate new storage.
bool isValueDtypeConversion(Operation &op) {
  auto cast = dyn_cast<Torch::AtenToDtypeOp>(&op);
  if (!cast) {
    return false;
  }
  auto input = dyn_cast<Torch::ValueTensorType>(cast.getSelf().getType());
  auto result = dyn_cast<Torch::ValueTensorType>(cast.getType());
  if (!input || !input.hasDtype() || !result || !result.hasDtype()) {
    return false;
  }
  Type from = input.getDtype();
  Type to = result.getDtype();
  return from != to && from.isIntOrFloat() && to.isIntOrFloat() &&
         isLayoutPreservingDtypeCast(cast, to);
}

/// Determine whether the PyTorch driver must retain this operation.
FailureOr<bool> isDriverBoundary(
    Operation &op, const PartitionPlan &plan,
    const std::function<std::optional<bool>(std::string_view)> &schema,
    llvm::StringMap<std::optional<bool>> &schemaCache) {
  StringRef name = op.getName().getStringRef();
  bool boundary =
      isCustomOp(op) || isExplicitBoundary(name) || isDriverList(op, plan);
  if (name.starts_with("torch.aten.") && schema) {
    auto [it, inserted] = schemaCache.try_emplace(name);
    if (inserted) {
      it->second = schema(std::string_view(name.data(), name.size()));
    }
    if (!it->second) {
      return op.emitError("unknown ATen schema: ") << name;
    }
    boundary = boundary || (*it->second && !isValueDtypeConversion(op));
  } else if (name.starts_with("torch.aten.")) {
    if (!op.getName().isRegistered()) {
      return op.emitError("unknown ATen operation: ") << name;
    }
    boundary = boundary || (!op.hasTrait<Torch::OpTrait::HasValueSemantics>() &&
                            !isValueDtypeConversion(op));
  }
  if (!boundary && !name.starts_with("torch.aten.") &&
      !name.starts_with("torch.constant.") &&
      name != Torch::ValueTensorLiteralOp::getOperationName() &&
      name != Torch::PrimListConstructOp::getOperationName() &&
      name != Torch::PrimListUnpackOp::getOperationName()) {
    if (!op.getName().isRegistered()) {
      return op.emitError("unknown Torch operation: ") << name;
    }
    boundary = !op.hasTrait<Torch::OpTrait::HasValueSemantics>();
  }
  return boundary;
}

/// Recognize supported views with an importer-provided contiguous-layout proof.
/// A view changes a tensor's shape or selected region while potentially sharing
/// its input's storage. `kashi.dense_view` records that the FX graph importer
/// checked both input and output as contiguous: for a [2,3] tensor, for
/// example, adjacent columns are one element apart and adjacent rows are three
/// apart. An arbitrary-stride tensor can instead have gaps or a different axis
/// order. Torch tensor types alone do not retain this information. The marker
/// proves layout, not safe alias use.
bool isDenseView(Operation &op) {
  return isa<Torch::AtenViewOp, Torch::AtenReshapeOp, Torch::AtenSelectIntOp,
             Torch::AtenUnsqueezeOp>(op) &&
         op.hasAttrOfType<UnitAttr>("kashi.dense_view") &&
         isa<Torch::ValueTensorType>(op.getOperand(0).getType()) &&
         isa<Torch::ValueTensorType>(op.getResult(0).getType());
}

/// Require every view parameter after the tensor input to be a known constant.
/// These operands describe shapes, axes, or indices. A contiguous-layout marker
/// does not make a runtime shape list or index constant, and IREE's view
/// lowering here needs those parameters during compilation. Constant shape
/// lists are recognized through `plan.constants`, along with their constant
/// elements.
bool hasConstantViewParameters(Operation &op, const PartitionPlan &plan) {
  return llvm::all_of(op.getOperands().drop_front(), [&](Value operand) {
    return plan.constants.contains(operand.getDefiningOp());
  });
}

// Before (abridged driver IR, treating every view as a boundary):
//   %x = func.call @segment_0(%input)          // neg, shape [T,8]
//   %v = torch.aten.view %x, %shape {kashi.dense_view}
//   %out = func.call @segment_1(%v)            // relu, shape [T,2,4]
//
// After (driver):
//   %out = func.call @segment_0(%input)
// After (outlined @segment_0 body):
//   %x = torch.aten.neg %input
//   %v = torch.aten.view %x, %shape {kashi.dense_view}
//   %out = torch.aten.relu %v
//   return %out
//
/// Remove a view boundary only when ALL its users are safe within one run.
/// `body` is the original block and `plan` contains its tentative boundaries
/// and constants. Update those boundaries in place; do not rewrite the view
/// itself. A layout proof alone is insufficient: a returned view, a mutating
/// user, or even one reader beyond another boundary keeps the view in the
/// driver so shared storage and later writes remain observable.
void keepInternalViews(Block &body, PartitionPlan &plan) {
  llvm::DenseSet<Operation *> readers;
  // Track accepted readers later in the current run while walking backwards;
  // the set never spans a retained boundary. This classifies a view's consumers
  // first, including chains of views and multiple independent readers.
  // Reset at every retained boundary: in `view(base); mutate(base);
  // read(view)`, the read must see the mutation. Carrying readers across that
  // cut could admit the earlier view into a different segment and lose the
  // shared-storage link.
  for (Operation &op : llvm::reverse(body.without_terminator())) {
    if (plan.boundaries.contains(&op)) {
      if (!isDenseView(op) || !hasConstantViewParameters(op, plan) ||
          op.getResult(0).use_empty() ||
          !llvm::all_of(op.getResult(0).getUsers(), [&](Operation *user) {
            return readers.contains(user);
          })) {
        readers.clear();
        continue;
      }
      plan.boundaries.erase(&op);
      readers.insert(&op);
    } else if (op.hasTrait<Torch::OpTrait::HasValueSemantics>()) {
      readers.insert(&op);
    }
  }
}

/// Resolve values in order; a missing mapping is a partition construction bug.
SmallVector<Value> mapped(ValueRange values, const IRMapping &mapping) {
  return llvm::map_to_vector(
      values, [&](Value value) { return mapping.lookup(value); });
}

// Before (abridged driver IR, treating `to.dtype` as a potential alias):
//   %x = func.call @segment_0(%input)          // neg, f32 elements
//   %int = torch.aten.to.dtype %x, %si32, %false, %false, %none
//   %out = func.call @segment_1(%int)          // relu, si32 elements
//
// After (driver):
//   %out = func.call @segment_0(%input)
// After (outlined @segment_0 body; constant definitions abbreviated):
//   %x = torch.aten.neg %input
//   %int = torch.aten.to.dtype %x, %si32, %false, %false, %none
//   %out = torch.aten.relu %int
//   return %out
//
// The boundary can disappear for an actual dtype change since the output
// cannot alias the input. Unlike the view exception, this does not need all
// result readers to be local: its fresh storage may safely leave the segment.
//
/// Plan runs without changing `body`, rejecting unsupported source operations.
/// Populate `plan` with constants and tentative driver boundaries first, then
/// reconsider internal dense views once all constants and consumers are known.
/// Only afterwards assign operations to segments: assigning them earlier would
/// leave obsolete cuts where a safe view boundary has just been removed.
LogicalResult classifySourceOps(
    Block &body, PartitionPlan &plan,
    const std::function<std::optional<bool>(std::string_view)> &schema) {
  llvm::StringMap<std::optional<bool>> schemaCache;
  bool hasDenseView = false;
  for (Operation &op : body.without_terminator()) {
    StringRef name = op.getName().getStringRef();
    if (op.getNumRegions()) {
      return op.emitError("nested regions are not supported");
    }
    if (!name.starts_with("torch.")) {
      return op.emitError("unsupported source operation: ") << name;
    }
    auto boundary = isDriverBoundary(op, plan, schema, schemaCache);
    if (failed(boundary)) {
      return failure();
    }
    // FailureOr hides has_value(); the failed() check above proves success.
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
    if (*boundary) {
      plan.boundaries.insert(&op);
      hasDenseView |= isDenseView(op);
      continue;
    }

    bool constant = name.starts_with("torch.constant.") ||
                    name == Torch::ValueTensorLiteralOp::getOperationName();
    bool constantList =
        name == Torch::PrimListConstructOp::getOperationName() &&
        llvm::all_of(op.getOperands(), [&](Value value) {
          return plan.constants.contains(value.getDefiningOp());
        });
    if (!constant && !constantList) {
      continue;
    }

    if (constant && op.getNumOperands()) {
      return op.emitError("constant with operands: ") << name;
    }
    if (name == Torch::ConstantDeviceOp::getOperationName()) {
      StringRef device = op.getAttrOfType<StringAttr>("value").getValue();
      if (plan.sourceDevice && device != *plan.sourceDevice) {
        return op.emitError("multiple source devices are unsupported: ")
               << *plan.sourceDevice << " and " << device;
      }
      if (!plan.sourceDevice) {
        plan.sourceDevice = device.str();
      }
    }
    plan.constants.insert(&op);
  }
  if (hasDenseView) {
    keepInternalViews(body, plan);
  }
  plan.segments.emplace_back();
  for (Operation &op : body.without_terminator()) {
    if (plan.boundaries.contains(&op)) {
      plan.segments.emplace_back();
    } else if (!plan.constants.contains(&op)) {
      plan.membership.try_emplace(&op, plan.segments.size() - 1);
      plan.segments.back().ops.push_back(&op);
    }
  }
  return success();
}

/// Collect a constant and all the constants it needs.
void collectConstantClosure(Operation &op,
                            llvm::DenseSet<Operation *> &needed) {
  if (!needed.insert(&op).second) {
    return;
  }
  // Only constant lists have operands, all defined by earlier constants.
  for (Value element : op.getOperands()) {
    collectConstantClosure(*element.getDefiningOp(), needed);
  }
}

/// Determine the live inputs, outputs, and constant closure of a segment.
LogicalResult computeSegmentABI(const PartitionPlan &plan, size_t index,
                                StringRef name, Segment &segment,
                                llvm::DenseSet<Operation *> &neededConstants) {
  llvm::DenseSet<Value> seenInputs;
  auto isLocal = [&](Operation *op) {
    auto it = plan.membership.find(op);
    return it != plan.membership.end() && it->second == index;
  };

  // Scan operations in block order and operands in operand order. The first
  // use of each nonlocal value fixes its argument position: if the run uses
  // %b before %a, it takes (%b, %a) even if @main declares (%a, %b).
  // Constants are cloned instead of taking up argument positions.
  //
  // Values used outside the run are returned in definition order (result
  // number within each op). A run defining %a then %b returns (%a, %b) even
  // if the custom op that consumes them takes (%b, %a).
  for (Operation *op : segment.ops) {
    for (Value operand : op->getOperands()) {
      Operation *def = operand.getDefiningOp();
      if (def && plan.constants.contains(def)) {
        collectConstantClosure(*def, neededConstants);
        continue;
      }
      if (isLocal(def) || !seenInputs.insert(operand).second) {
        continue;
      }
      if (!supportsBoundaryType(operand.getType())) {
        return op->emitError("unsupported live-in for ")
               << name << ": " << operand.getType();
      }
      segment.inputs.push_back(operand);
    }
    for (Value result : op->getResults()) {
      if (llvm::all_of(result.getUsers(), isLocal)) {
        continue;
      }
      if (!supportsBoundaryType(result.getType())) {
        return op->emitError("unsupported live-out for ")
               << name << ": " << result.getType();
      }
      segment.outputs.push_back(result);
    }
  }
  return success();
}

void collectSources(Operation *op, SmallVectorImpl<int64_t> &ids) {
  if (auto owner = op->getAttrOfType<IntegerAttr>("kashi.fx_owner")) {
    ids.push_back(owner.getInt());
  }
  if (auto sources = op->getAttrOfType<DenseI64ArrayAttr>("kashi.fx_source")) {
    for (int64_t id : sources.asArrayRef()) {
      if (id >= 0) {
        ids.push_back(id);
      }
    }
  }
}

/// Ensure's all expected sources are owners are present in the IR after
/// pre-partition passes
LogicalResult verifySources(func::FuncOp main) {
  auto expected = main->getAttrOfType<DenseI64ArrayAttr>("kashi.fx_expected");
  if (!expected) {
    return success();
  }
  SmallVector<int64_t> actual;
  for (Operation &op : main.front().without_terminator()) {
    collectSources(&op, actual);
  }
  if (auto removed =
          main->getAttrOfType<DenseI64ArrayAttr>("kashi.fx_elided")) {
    llvm::append_range(actual, removed.asArrayRef());
  }
  llvm::sort(actual);
  if (expected.asArrayRef() != ArrayRef<int64_t>(actual)) {
    return main.emitError("pre-partition rewrite changed FX provenance");
  }
  return success();
}

/// Clone a segment body and return its live outputs.
void populateSegmentBody(Segment &segment, const ConstantOps &constants,
                         const llvm::DenseSet<Operation *> &neededConstants,
                         Location returnLoc) {
  Block &entry = *segment.function.addEntryBlock();
  OpBuilder builder = OpBuilder::atBlockEnd(&entry);
  IRMapping mapping;
  mapping.map(segment.inputs, entry.getArguments());

  // Clone only the needed constants, in source order so list elements are
  // mapped before the list itself. Device rewriting is segment-local.
  for (Operation *op : constants) {
    if (!neededConstants.contains(op)) {
      continue;
    }
    Operation &clone = *builder.clone(*op, mapping);
    if (op->getName().getStringRef() ==
            Torch::ConstantDeviceOp::getOperationName() &&
        op->getAttrOfType<StringAttr>("value").getValue().starts_with("cuda")) {
      clone.setAttr("value", builder.getStringAttr("cpu"));
    }
  }
  for (Operation *op : segment.ops) {
    builder.clone(*op, mapping);
  }
  func::ReturnOp::create(builder, returnLoc, mapped(segment.outputs, mapping));
}

/// Outline each nonempty segment as a definition in the segment module and a
/// matching private declaration in the driver. Compute its ordered SSA
/// interface once so the definition and its driver calls share the same ABI.
LogicalResult outlineSegments(PartitionPlan &plan, Partition &result,
                              func::FuncOp main, func::ReturnOp ret) {
  OpBuilder segmentBuilder = OpBuilder::atBlockEnd(result.segments->getBody());
  OpBuilder driverBuilder = OpBuilder::atBlockEnd(result.driver->getBody());
  for (auto [index, segment] : llvm::enumerate(plan.segments)) {
    if (segment.ops.empty()) {
      continue;
    }

    std::string name = "segment_" + std::to_string(index);
    llvm::DenseSet<Operation *> neededConstants;
    if (failed(
            computeSegmentABI(plan, index, name, segment, neededConstants))) {
      return failure();
    }

    auto signature =
        segmentBuilder.getFunctionType(TypeRange(ValueRange(segment.inputs)),
                                       TypeRange(ValueRange(segment.outputs)));
    segment.function =
        func::FuncOp::create(segmentBuilder, main.getLoc(), name, signature);
    populateSegmentBody(segment, plan.constants, neededConstants, ret.getLoc());
    func::FuncOp::create(driverBuilder, main.getLoc(), name, signature)
        .setPrivate();
  }
  return success();
}

/// Insert a driver call to an outlined segment and map its results.
void callSegment(OpBuilder &builder, Location loc, const Segment &segment,
                 IRMapping &mapping) {
  if (!segment.function) {
    return;
  }
  auto call = func::CallOp::create(builder, loc, segment.function,
                                   mapped(segment.inputs, mapping));
  SmallVector<int64_t> members;
  for (Operation *op : segment.ops) {
    collectSources(op, members);
  }
  if (!members.empty()) {
    SmallVector<int64_t> outputs;
    for (Value value : segment.outputs) {
      auto result = cast<OpResult>(value);
      auto sources = result.getOwner()->getAttrOfType<DenseI64ArrayAttr>(
          "kashi.fx_source");
      int64_t index = result.getResultNumber();
      outputs.push_back(sources && index < sources.size() ? sources[index]
                                                          : -1);
    }
    call->setAttr("kashi.fx_members", builder.getDenseI64ArrayAttr(members));
    call->setAttr("kashi.fx_source", builder.getDenseI64ArrayAttr(outputs));
  }
  // The same ABI order binds return operand i to call result i and restores
  // its source SSA identity for custom ops and later segment calls.
  mapping.map(segment.outputs, call.getResults());
}

/// Rebuild the driver with calls replacing outlined runs.
void buildDriver(ModuleOp driver, const PartitionPlan &plan, func::FuncOp main,
                 func::ReturnOp ret) {
  OpBuilder builder = OpBuilder::atBlockEnd(driver.getBody());
  auto driverMain = func::FuncOp::create(builder, main.getLoc(), "main",
                                         main.getFunctionType());
  if (auto elided = main->getAttr("kashi.fx_elided")) {
    driverMain->setAttr("kashi.fx_elided", elided);
  }
  Block &entry = *driverMain.addEntryBlock();
  builder.setInsertionPointToEnd(&entry);
  IRMapping mapping;
  Block &sourceBody = main.getBody().front();
  mapping.map(sourceBody.getArguments(), entry.getArguments());

  size_t index = 0;
  for (Operation &op : sourceBody.without_terminator()) {
    if (plan.boundaries.contains(&op)) {
      callSegment(builder, op.getLoc(), plan.segments[index++], mapping);
    } else if (!plan.constants.contains(&op)) {
      continue;
    }
    builder.clone(op, mapping);
  }
  callSegment(builder, ret.getLoc(), plan.segments[index], mapping);
  builder.clone(*ret, mapping);
}
} // namespace

/// Split imported Torch IR into a driver and compiled segments.
FailureOr<Partition> partitionTorchModule(
    ModuleOp source,
    const std::function<std::optional<bool>(std::string_view)> &schema) {
  auto &operations = source.getBody()->getOperations();
  if (!llvm::hasSingleElement(operations)) {
    return source.emitError(
        "expected a module containing only func.func @main");
  }
  auto main = dyn_cast<func::FuncOp>(operations.front());
  if (!main || main.getSymName() != "main" ||
      !llvm::hasSingleElement(main.getBody())) {
    return source.emitError("expected a single block in func.func @main");
  }
  Block &body = main.getBody().front();
  auto ret = dyn_cast_or_null<func::ReturnOp>(body.getTerminator());
  if (!ret) {
    return main.emitError("expected func.return at the end of @main");
  }

  PartitionPlan plan;
  if (failed(verifySources(main)) ||
      failed(classifySourceOps(body, plan, schema))) {
    return failure();
  }

  Partition result{ModuleOp::create(source.getLoc()),
                   ModuleOp::create(source.getLoc()),
                   std::move(plan.sourceDevice)};
  if (failed(outlineSegments(plan, result, main, ret))) {
    return failure();
  }

  buildDriver(*result.driver, plan, main, ret);
  result.segments->walk([](Operation *op) {
    op->removeAttr("kashi.fx_source");
    op->removeAttr("kashi.fx_owner");
  });
  if (failed(verify(*result.driver))) {
    return failure();
  }
  return result;
}
} // namespace kashi
