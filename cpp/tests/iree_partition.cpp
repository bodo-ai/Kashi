#include "kashi/iree_partition.h"

#include <string>
#include <utility>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace {
using namespace mlir;
using Catch::Matchers::ContainsSubstring;

struct PartitionFixture {
  MLIRContext context;

  /// Load the dialects needed by the partition fixtures.
  PartitionFixture() {
    context.loadDialect<func::FuncDialect, torch::Torch::TorchDialect>();
  }

  /// Parse a Torch module for partition tests.
  OwningOpRef<ModuleOp> parse(llvm::StringRef text) {
    auto module = parseSourceString<ModuleOp>(text, &context);
    REQUIRE(static_cast<bool>(module));
    return module;
  }

  /// Partition a fixture and verify both resulting modules.
  kashi::Partition partition(ModuleOp module) {
    auto result = kashi::partitionTorchModule(module);
    REQUIRE(succeeded(result));
    // FailureOr hides has_value(); Catch aborts this test on failure above.
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
    return std::move(*result);
  }

  /// Check that invalid input emits the expected diagnostic.
  void reject(llvm::StringRef text, const char *expected) {
    auto module = parse(text);
    std::string diagnostics;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic &diagnostic) {
      llvm::raw_string_ostream stream(diagnostics);
      diagnostic.print(stream);
      stream << '\n';
      return success();
    });
    CHECK(failed(kashi::partitionTorchModule(*module)));
    CHECK_THAT(diagnostics, ContainsSubstring(expected));
  }
};

/// Print a module for textual IR assertions.
std::string print(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream);
  return text;
}
} // namespace

TEST_CASE_METHOD(PartitionFixture,
                 "Allocation stays in the driver with the original device",
                 "[partition]") {
  auto source = parse(R"mlir(
module {
  func.func @main() -> !torch.vtensor<[4],f32> {
    %four = torch.constant.int 4
    %dtype = torch.constant.int 6
    %none = torch.constant.none
    %cuda = torch.constant.device "cuda:2"
    %shape = torch.prim.ListConstruct %four : (!torch.int) -> !torch.list<int>
    %buffer = torch.aten.empty.memory_format %shape, %dtype, %none, %cuda, %none, %none : !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.none, !torch.none -> !torch.vtensor<[4],f32>
    return %buffer : !torch.vtensor<[4],f32>
  }
}
)mlir");
  const auto before = print(*source);
  auto result = partition(*source);
  CHECK(succeeded(verify(*result.segments)));
  CHECK(succeeded(verify(*result.driver)));
  CHECK(result.sourceDevice == "cuda:2");
  CHECK(print(*source) == before);
  CHECK(result.segments->getBody()->empty());
  CHECK_THAT(print(*result.driver),
             ContainsSubstring("torch.aten.empty.memory_format"));
  CHECK_THAT(print(*result.driver),
             ContainsSubstring("torch.constant.device \"cuda:2\""));
}

TEST_CASE_METHOD(PartitionFixture,
                 "Zero allocation stays in the driver across mutation",
                 "[partition]") {
  // GDN writes only part of its output, so the unmodified elements must stay
  // zero and the custom op must receive the original PyTorch allocation.
  auto source = parse(R"mlir(
module {
  func.func @main() -> !torch.vtensor<[4],f32> {
    %four = torch.constant.int 4
    %dtype = torch.constant.int 6
    %none = torch.constant.none
    %cuda = torch.constant.device "cuda:2"
    %shape = torch.prim.ListConstruct %four : (!torch.int) -> !torch.list<int>
    %buffer = torch.aten.zeros %shape, %dtype, %none, %cuda, %none : !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.none -> !torch.vtensor<[4],f32>
    torch.operator "torch.test.mutate"(%buffer) : (!torch.vtensor<[4],f32>) -> ()
    return %buffer : !torch.vtensor<[4],f32>
  }
}
)mlir");
  auto result = partition(*source);
  CHECK(result.segments->getBody()->empty());
  auto main = result.driver->lookupSymbol<func::FuncOp>("main");
  REQUIRE(main);
  Operation *allocation = nullptr;
  Operation *mutation = nullptr;
  for (Operation &op : main.getBody().front()) {
    if (op.getName().getStringRef() == "torch.aten.zeros") {
      allocation = &op;
    } else if (op.getName().getStringRef() == "torch.operator") {
      mutation = &op;
    }
  }
  REQUIRE(allocation);
  REQUIRE(mutation);
  CHECK(mutation->getOperand(0) == allocation->getResult(0));
  CHECK(main.getBody().front().back().getOperand(0) ==
        allocation->getResult(0));
}

TEST_CASE_METHOD(PartitionFixture,
                 "Partition preserves a non-CUDA device clone", "[partition]") {
  auto source = parse(R"mlir(
module {
  func.func @main() -> !torch.vtensor<[4],f32> {
    %four = torch.constant.int 4
    %dtype = torch.constant.int 6
    %none = torch.constant.none
    %device = torch.constant.device "meta"
    %shape = torch.prim.ListConstruct %four : (!torch.int) -> !torch.list<int>
    %buffer = torch.aten.empty.memory_format %shape, %dtype, %none, %device, %none, %none : !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.none, !torch.none -> !torch.vtensor<[4],f32>
    return %buffer : !torch.vtensor<[4],f32>
  }
}
)mlir");
  auto result = partition(*source);
  CHECK(result.sourceDevice == "meta");
  CHECK(result.segments->getBody()->empty());
  CHECK_THAT(print(*result.driver),
             ContainsSubstring("torch.constant.device \"meta\""));
}

TEST_CASE_METHOD(
    PartitionFixture,
    "Partition clones transitive list constants once in definition order",
    "[partition]") {
  auto source = parse(R"mlir(
module {
  func.func @main() -> !torch.list<int> {
    %one = torch.constant.int 1
    %row = torch.prim.ListConstruct %one, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %rows = torch.prim.ListConstruct %row, %row : (!torch.list<int>, !torch.list<int>) -> !torch.list<list<int>>
    %first, %second = torch.prim.ListUnpack %rows : !torch.list<list<int>> -> !torch.list<int>, !torch.list<int>
    return %second : !torch.list<int>
  }
}
)mlir");
  auto result = partition(*source);
  CHECK_FALSE(result.sourceDevice.has_value());
  CHECK(succeeded(verify(*result.segments)));
  CHECK(succeeded(verify(*result.driver)));
  auto segment = result.segments->lookupSymbol<func::FuncOp>("segment_0");
  REQUIRE(segment);
  CHECK(segment.getNumArguments() == 0);
  CHECK(segment.getFunctionType().getNumResults() == 1);
  auto &body = segment.getBody().front();
  REQUIRE(llvm::range_size(body) == 5);
  auto op = body.begin();
  Value one = op++->getResult(0);
  Operation &row = *op++;
  REQUIRE(row.getNumOperands() == 2);
  CHECK(row.getOperand(0) == one);
  CHECK(row.getOperand(1) == one);
  Operation &rows = *op++;
  REQUIRE(rows.getNumOperands() == 2);
  CHECK(rows.getOperand(0) == row.getResult(0));
  CHECK(rows.getOperand(1) == row.getResult(0));
  auto &unpack = *op++;
  CHECK(unpack.getOperand(0) == rows.getResult(0));
  CHECK(op->getOperand(0) == unpack.getResult(1));
}

TEST_CASE_METHOD(PartitionFixture,
                 "Partition rejects unsupported types crossing its ABI",
                 "[partition]") {
  SECTION("live in") {
    reject(R"mlir(
module {
  func.func @main(%f: !torch.float) -> !torch.list<float> {
    %list = torch.prim.ListConstruct %f : (!torch.float) -> !torch.list<float>
    return %list : !torch.list<float>
  }
}
)mlir",
           "unsupported live-in for segment_0");
  }
  SECTION("live out with both a local and an external user") {
    reject(R"mlir(
module {
  func.func @main(%x: !torch.vtensor<[],f32>) -> !torch.list<float> {
    %f = torch.aten.Float.Tensor %x : !torch.vtensor<[],f32> -> !torch.float
    %list = torch.prim.ListConstruct %f : (!torch.float) -> !torch.list<float>
    torch.operator "torch.test.scalar"(%f) : (!torch.float) -> ()
    return %list : !torch.list<float>
  }
}
)mlir",
           "unsupported live-out for segment_0");
  }
}

TEST_CASE_METHOD(PartitionFixture,
                 "Partition validates the source module shape and operations",
                 "[partition]") {
  SECTION("empty module") {
    reject("module {}", "expected a module containing only func.func @main");
  }
  SECTION("extra function") {
    reject(
        "module { func.func @main() { return } func.func @other() { return } }",
        "expected a module containing only func.func @main");
  }
  SECTION("non-function top-level operation") {
    reject("module { module {} }",
           "expected a single block in func.func @main");
  }
  SECTION("wrong entry name") {
    reject("module { func.func @other() { return } }",
           "expected a single block in func.func @main");
  }
  SECTION("declaration without a body") {
    reject("module { func.func private @main() }",
           "expected a single block in func.func @main");
  }
  SECTION("nested region") {
    context.allowUnregisteredDialects();
    reject("module { func.func @main() { \"test.region\"() ({}) : () -> () "
           "return } }",
           "nested regions are not supported");
  }
  SECTION("non-Torch source operation") {
    reject(
        "module { func.func @main() { func.call @main() : () -> () return } }",
        "unsupported source operation: func.call");
  }
  SECTION("conflicting devices, even if unused") {
    reject(R"mlir(
module {
  func.func @main() {
    %cuda = torch.constant.device "cuda:2"
    %cpu = torch.constant.device "cpu"
    return
  }
}
)mlir",
           "multiple source devices are unsupported: cuda:2 and cpu");
  }
}

TEST_CASE_METHOD(PartitionFixture,
                 "Partition skips leading adjacent and trailing empty runs",
                 "[partition]") {
  auto source = parse(R"mlir(
module {
  func.func @main(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
    %a = torch.operator "torch.test.first"(%x) : (!torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32>
    %b = torch.operator "torch.test.second"(%a) : (!torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32>
    %c = torch.aten.relu %b : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    %d = torch.operator "torch.test.last"(%c) : (!torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32>
    return %d : !torch.vtensor<[4],f32>
  }
}
)mlir");
  auto result = partition(*source);
  CHECK(succeeded(verify(*result.segments)));
  CHECK(succeeded(verify(*result.driver)));
  CHECK(llvm::hasSingleElement(result.segments->getBody()->getOperations()));
  auto segment = result.segments->lookupSymbol<func::FuncOp>("segment_2");
  REQUIRE(segment);
  CHECK(llvm::range_size(result.driver->getBody()->getOperations()) == 2);
  auto declaration = result.driver->lookupSymbol<func::FuncOp>("segment_2");
  REQUIRE(declaration);
  CHECK(declaration.isPrivate());
  CHECK(declaration.isExternal());
  CHECK(declaration.getFunctionType() == segment.getFunctionType());

  auto main = result.driver->lookupSymbol<func::FuncOp>("main");
  REQUIRE(main);
  auto &body = main.getBody().front();
  REQUIRE(llvm::range_size(body) == 5);
  auto op = body.begin();
  Operation &first = *op++;
  Operation &second = *op++;
  auto call = dyn_cast<func::CallOp>(&*op++);
  REQUIRE(call);
  CHECK(call.getCallee() == "segment_2");
  Operation &last = *op++;
  CHECK(first.getOperand(0) == body.getArgument(0));
  CHECK(second.getOperand(0) == first.getResult(0));
  CHECK(call.getOperand(0) == second.getResult(0));
  CHECK(last.getOperand(0) == call.getResult(0));
  CHECK(op->getOperand(0) == last.getResult(0));
}

TEST_CASE_METHOD(PartitionFixture,
                 "View and split preserve storage across mutation",
                 "[partition]") {
  auto source = parse(R"mlir(
module {
  func.func @main(%x: !torch.vtensor<[4],f32>) -> (!torch.vtensor<[4],f32>, !torch.vtensor<[2],f32>) {
    %two = torch.constant.int 2
    %zero = torch.constant.int 0
    %sizes = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %parts = torch.aten.split_with_sizes %x, %sizes, %zero : !torch.vtensor<[4],f32>, !torch.list<int>, !torch.int -> !torch.list<vtensor>
    %left, %right = torch.prim.ListUnpack %parts : !torch.list<vtensor> -> !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>
    torch.operator "torch.test.mutate"(%left) : (!torch.vtensor<[2],f32>) -> ()
    return %x, %left : !torch.vtensor<[4],f32>, !torch.vtensor<[2],f32>
  }
}
)mlir");
  auto result = partition(*source);
  CHECK(result.segments->getBody()->empty());
  auto text = print(*result.driver);
  CHECK_THAT(text, ContainsSubstring("torch.aten.split_with_sizes"));
  CHECK_THAT(text, ContainsSubstring("torch.prim.ListUnpack"));
  CHECK_THAT(text, ContainsSubstring("torch.test.mutate"));
  auto main = result.driver->lookupSymbol<func::FuncOp>("main");
  REQUIRE(main);
  auto &body = main.getBody().front();
  Operation *split = nullptr;
  Operation *unpack = nullptr;
  Operation *mutation = nullptr;
  for (Operation &op : body) {
    auto name = op.getName().getStringRef();
    if (name == "torch.aten.split_with_sizes") {
      split = &op;
    } else if (name == "torch.prim.ListUnpack") {
      unpack = &op;
    } else if (name == "torch.operator") {
      mutation = &op;
    }
  }
  REQUIRE(split);
  REQUIRE(unpack);
  REQUIRE(mutation);
  CHECK(split->getOperand(0) == body.getArgument(0));
  CHECK(unpack->getOperand(0) == split->getResult(0));
  CHECK(mutation->getOperand(0) == unpack->getResult(0));
  auto &ret = body.back();
  CHECK(ret.getOperand(0) == body.getArgument(0));
  CHECK(ret.getOperand(1) == unpack->getResult(0));
  CHECK(succeeded(verify(*result.driver)));
}

TEST_CASE_METHOD(PartitionFixture,
                 "Dynamic shapes and lists stay in the driver", "[partition]") {
  auto source = parse(R"mlir(
module {
  func.func @main(%x: !torch.vtensor<[?],f32>, %dim: !torch.int) -> !torch.vtensor<[?],f32> {
    %size = torch.aten.size.int %x, %dim : !torch.vtensor<[?],f32>, !torch.int -> !torch.int
    %shape = torch.prim.ListConstruct %size : (!torch.int) -> !torch.list<int>
    %view = torch.aten.view %x, %shape : !torch.vtensor<[?],f32>, !torch.list<int> -> !torch.vtensor<[?],f32>
    return %view : !torch.vtensor<[?],f32>
  }
}
)mlir");
  auto result = partition(*source);
  CHECK(result.segments->getBody()->empty());
  auto text = print(*result.driver);
  CHECK_THAT(text, ContainsSubstring("torch.aten.size.int"));
  CHECK_THAT(text, ContainsSubstring("torch.prim.ListConstruct"));
  CHECK_THAT(text, ContainsSubstring("torch.aten.view"));
  CHECK(succeeded(verify(*result.driver)));
}

TEST_CASE_METHOD(PartitionFixture,
                 "Dense view chains stay in one segment with all readers",
                 "[partition]") {
  auto source = parse(R"mlir(
module {
  func.func @main(%x: !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[8,1],f32>, !torch.vtensor<[8,1],f32>) {
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %base = torch.aten.neg %x : !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
    %row = torch.aten.select.int %base, %zero, %one {kashi.dense_view}
        : !torch.vtensor<[2,8],f32>, !torch.int, !torch.int -> !torch.vtensor<[8],f32>
    %column = torch.aten.unsqueeze %row, %one {kashi.dense_view}
        : !torch.vtensor<[8],f32>, !torch.int -> !torch.vtensor<[8,1],f32>
    %positive = torch.aten.relu %column : !torch.vtensor<[8,1],f32> -> !torch.vtensor<[8,1],f32>
    %negative = torch.aten.neg %column : !torch.vtensor<[8,1],f32> -> !torch.vtensor<[8,1],f32>
    return %positive, %negative : !torch.vtensor<[8,1],f32>, !torch.vtensor<[8,1],f32>
  }
}
)mlir");
  auto result = partition(*source);
  CHECK(succeeded(verify(*result.segments)));
  CHECK(succeeded(verify(*result.driver)));
  CHECK(llvm::hasSingleElement(result.segments->getOps<func::FuncOp>()));

  auto main = result.driver->lookupSymbol<func::FuncOp>("main");
  REQUIRE(main);
  auto &body = main.getBody().front();
  // Both readers must stay with the view. Return their fresh computed tensors,
  // not %column: returning that intermediate would expose its shared storage.
  auto calls = body.getOps<func::CallOp>();
  REQUIRE(llvm::hasSingleElement(calls));
  auto call = *calls.begin();
  const auto driver = print(*result.driver);
  CHECK_THAT(driver, !ContainsSubstring("torch.aten.select.int"));
  CHECK_THAT(driver, !ContainsSubstring("torch.aten.unsqueeze"));
  CHECK(call.getOperand(0) == body.getArgument(0));
  CHECK(body.back().getOperands() == call.getResults());
}

TEST_CASE_METHOD(PartitionFixture,
                 "An escaping dense-input slice stays in the driver",
                 "[partition]") {
  auto source = parse(R"mlir(
module {
  func.func @main(%packed: !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],f32>) {
    %axis = torch.constant.int -1
    %zero = torch.constant.int 0
    %four = torch.constant.int 4
    %one = torch.constant.int 1
    %gate = torch.aten.slice.Tensor %packed, %axis, %zero, %four, %one {kashi.dense_slice_input} : !torch.vtensor<[2,8],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,4],f32>
    %silu = torch.aten.silu %gate : !torch.vtensor<[2,4],f32> -> !torch.vtensor<[2,4],f32>
    return %silu, %gate : !torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],f32>
  }
}
)mlir");
  auto result = partition(*source);
  REQUIRE(succeeded(verify(*result.driver)));
  CHECK_THAT(print(*result.driver),
             ContainsSubstring("torch.aten.slice.Tensor"));
}

TEST_CASE_METHOD(PartitionFixture,
                 "Slices require a dense input proof and a unit step",
                 "[partition]") {
  auto source = parse(R"mlir(
module {
  func.func @main(%x: !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],f32>) {
    %axis = torch.constant.int -1
    %zero = torch.constant.int 0
    %four = torch.constant.int 4
    %eight = torch.constant.int 8
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %unknown_layout = torch.aten.slice.Tensor %x, %axis, %zero, %four, %one : !torch.vtensor<[2,8],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,4],f32>
    %a = torch.aten.silu %unknown_layout : !torch.vtensor<[2,4],f32> -> !torch.vtensor<[2,4],f32>
    %strided = torch.aten.slice.Tensor %x, %axis, %zero, %eight, %two {kashi.dense_slice_input} : !torch.vtensor<[2,8],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,4],f32>
    %b = torch.aten.silu %strided : !torch.vtensor<[2,4],f32> -> !torch.vtensor<[2,4],f32>
    return %a, %b : !torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],f32>
  }
}
)mlir");
  auto result = partition(*source);
  auto main = result.driver->lookupSymbol<func::FuncOp>("main");
  REQUIRE(main);
  CHECK(llvm::range_size(
            main.front().getOps<torch::Torch::AtenSliceTensorOp>()) == 2);
}

TEST_CASE_METHOD(PartitionFixture,
                 "Dense view with a runtime shape stays in the driver",
                 "[partition]") {
  // The marker proves contiguous storage, not a compile-time shape. Even with
  // local readers, this runtime list cannot enter the supported view lowering.
  auto source = parse(R"mlir(
module {
  func.func @main(%x: !torch.vtensor<[8],f32>, %shape: !torch.list<int>) -> !torch.vtensor<[?,?],f32> {
    %base = torch.aten.neg %x : !torch.vtensor<[8],f32> -> !torch.vtensor<[8],f32>
    %view = torch.aten.view %base, %shape {kashi.dense_view}
        : !torch.vtensor<[8],f32>, !torch.list<int> -> !torch.vtensor<[?,?],f32>
    %out = torch.aten.relu %view : !torch.vtensor<[?,?],f32> -> !torch.vtensor<[?,?],f32>
    return %out : !torch.vtensor<[?,?],f32>
  }
}
)mlir");
  auto result = partition(*source);
  CHECK(succeeded(verify(*result.segments)));
  CHECK(succeeded(verify(*result.driver)));

  auto main = result.driver->lookupSymbol<func::FuncOp>("main");
  REQUIRE(main);
  auto &body = main.getBody().front();
  REQUIRE(llvm::range_size(body) == 4);
  auto op = body.begin();
  auto producer = dyn_cast<func::CallOp>(&*op++);
  Operation &view = *op++;
  auto consumer = dyn_cast<func::CallOp>(&*op++);
  REQUIRE(producer);
  REQUIRE(consumer);
  REQUIRE(view.getName().getStringRef() == "torch.aten.view");
  CHECK(view.getOperand(0) == producer.getResult(0));
  CHECK(view.getOperand(1) == body.getArgument(1));
  CHECK(consumer.getOperand(0) == view.getResult(0));
}

TEST_CASE_METHOD(PartitionFixture, "An empty graph has no outlined segments",
                 "[partition]") {
  auto source = parse("module { func.func @main() { return } }");
  auto result = partition(*source);
  CHECK(result.segments->getBody()->empty());
  CHECK(succeeded(verify(*result.driver)));
}

TEST_CASE_METHOD(PartitionFixture,
                 "Schema metadata is cached and controls boundaries",
                 "[partition]") {
  const bool aliases = GENERATE(false, true);
  auto source = parse(R"mlir(
module {
  func.func @main(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
    %a = torch.aten.relu %x : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    %b = torch.aten.relu %a : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    return %b : !torch.vtensor<[4],f32>
  }
}
)mlir");
  int queries = 0;
  auto result =
      kashi::partitionTorchModule(*source, [&](std::string_view name) {
        CHECK(name == "torch.aten.relu");
        ++queries;
        return std::optional<bool>(aliases);
      });
  REQUIRE(succeeded(result));
  CHECK(queries == 1);
  // FailureOr hides has_value(); REQUIRE above aborts if the value is absent.
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
  auto partition = std::move(*result);
  CHECK(llvm::range_size(partition.segments->getOps<func::FuncOp>()) ==
        (aliases ? 0 : 1));
  CHECK(succeeded(verify(*partition.driver)));

  std::string diagnostics;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &diagnostic) {
    diagnostics = diagnostic.str();
    return success();
  });
  auto unknown = kashi::partitionTorchModule(
      *source,
      [](std::string_view) -> std::optional<bool> { return std::nullopt; });
  CHECK(failed(unknown));
  CHECK_THAT(diagnostics, ContainsSubstring("unknown ATen schema"));
}

TEST_CASE_METHOD(PartitionFixture,
                 "Numeric dtype changes require a supported memory format",
                 "[partition]") {
  const auto [format, compiled] =
      GENERATE(table<const char *, bool>({{"%none", true},
                                          {"%preserve", true},
                                          {"%contiguous", false},
                                          {"%channels_last", false},
                                          {"%runtime", false}}));
  CAPTURE(format);
  auto source = parse(
      std::string(R"mlir(
module {
  func.func @main(%x: !torch.vtensor<[4],f32>, %runtime: !torch.int) -> !torch.vtensor<[4],f64> {
    %dtype = torch.constant.int 7
    %preserve = torch.constant.int 1
    %contiguous = torch.constant.int 0
    %channels_last = torch.constant.int 2
    %false = torch.constant.bool false
    %none = torch.constant.none
    %base = torch.aten.relu %x : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    %converted = torch.aten.to.dtype %base, %dtype, %false, %false, )mlir") +
      format +
      R"mlir( : !torch.vtensor<[4],f32>, !torch.int, !torch.bool, !torch.bool, )mlir" +
      (StringRef(format) == "%none" ? "!torch.none" : "!torch.int") +
      R"mlir( -> !torch.vtensor<[4],f64>
    %out = torch.aten.relu %converted : !torch.vtensor<[4],f64> -> !torch.vtensor<[4],f64>
    return %out : !torch.vtensor<[4],f64>
  }
}
)mlir");
  auto result = partition(*source);
  CHECK(llvm::range_size(result.segments->getOps<func::FuncOp>()) ==
        (compiled ? 1 : 2));
  auto driver = result.driver->lookupSymbol<func::FuncOp>("main");
  CHECK(
      llvm::range_size(driver.front().getOps<torch::Torch::AtenToDtypeOp>()) ==
      (compiled ? 0 : 1));
}

TEST_CASE_METHOD(PartitionFixture, "Clone remains a driver allocation",
                 "[partition]") {
  auto source = parse(R"mlir(
module {
  func.func @main(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
    %none = torch.constant.none
    %copy = torch.aten.clone %x, %none : !torch.vtensor<[4],f32>, !torch.none -> !torch.vtensor<[4],f32>
    return %copy : !torch.vtensor<[4],f32>
  }
}
)mlir");
  auto result = partition(*source);
  CHECK(result.segments->getBody()->empty());
  CHECK_THAT(print(*result.driver), ContainsSubstring("torch.aten.clone"));
  CHECK(succeeded(verify(*result.driver)));
}
