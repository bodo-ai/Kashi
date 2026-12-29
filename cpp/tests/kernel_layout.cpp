#include "../lib/kernel_manifest_detail.h"

#include <string>
#include <utility>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/Stream/IR/StreamDialect.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "mlir/Dialect/Arith/IR/ArithDialect.h"
#include "mlir/Dialect/Func/IR/FuncDialect.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

namespace {
using namespace mlir;
using namespace mlir::iree_compiler;
using Catch::Matchers::ContainsSubstring;
using kashi::KernelIdentity;
using kashi::ScalarKind;
using kashi::TensorAccess;
using kashi::TensorArgument;

struct LayoutFixture {
  MLIRContext context;

  LayoutFixture() {
    context.loadDialect<func::FuncDialect, arith::ArithDialect,
                        IREE::Flow::FlowDialect, IREE::Stream::StreamDialect,
                        IREE::TensorExt::IREETensorExtDialect,
                        IREE::Util::UtilDialect>();
  }

  OwningOpRef<ModuleOp> parse(StringRef text) {
    auto module = parseSourceString<ModuleOp>(text, &context);
    REQUIRE(static_cast<bool>(module));
    return module;
  }

  std::vector<KernelIdentity> identify(StringRef text) {
    auto module = parse(text);
    std::optional<std::vector<KernelIdentity>> kernels =
        kashi::identifyKernels(*module);
    if (!kernels) {
      FAIL("Could not identify Flow kernels");
    }
    return std::move(*kernels);
  }

  void rejectStream(StringRef text, KernelIdentity identity,
                    const char *expected) {
    auto module = parse(text);
    std::string errors;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic &diagnostic) {
      llvm::raw_string_ostream stream(errors);
      diagnostic.print(stream);
      return success();
    });
    CHECK(failed(kashi::collectStreamLayout(*module, identity)));
    CHECK_THAT(errors, ContainsSubstring(expected));
  }
};

TEST_CASE_METHOD(LayoutFixture, "Flow aliases retain ordered typed arguments",
                 "[iree][layout]") {
  auto kernels = identify(R"mlir(
    flow.executable private @example {
      flow.executable.export public @body as("left")
      flow.executable.export public @body as("right")
      builtin.module {
        func.func @kashi_kernel_0() { return }
        func.func @body(
            %a: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x?x0xbf16>>,
            %b: i32, %c: f32, %d: i64, %e: index,
            %f: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<ui16>>,
            %g: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8xi8>>,
            %h: i1, %i: i8, %j: i16, %k: f16, %l: bf16, %m: f64) {
          return
        }
      }
    }
  )mlir");
  REQUIRE(kernels.size() == 2);
  CHECK(kernels[0].exportName == "left");
  CHECK(kernels[1].exportName == "right");
  CHECK(kernels[0].stableName != kernels[1].stableName);
  for (const auto &kernel : kernels) {
    CHECK(kernel.executable == "example");
    CHECK(kernel.stableName != "kashi_kernel_0");
    const auto &args = kernel.arguments;
    REQUIRE(args.size() == 13);
    CHECK(kernel.constantWordCount() == 13);
    CHECK(std::get<ScalarKind>(args[7]) == ScalarKind::I1);
    CHECK(std::get<ScalarKind>(args[8]) == ScalarKind::I8);
    CHECK(std::get<ScalarKind>(args[9]) == ScalarKind::I16);
    CHECK(std::get<ScalarKind>(args[10]) == ScalarKind::F16);
    CHECK(std::get<ScalarKind>(args[11]) == ScalarKind::BF16);
    CHECK(std::get<ScalarKind>(args[12]) == ScalarKind::F64);
    const auto &input = std::get<TensorArgument>(args[0]);
    CHECK(input.access == TensorAccess::ReadOnly);
    CHECK(input.element == "bf16");
    CHECK(input.shape == std::vector<int64_t>{2, -1, 0});
    CHECK(std::get<ScalarKind>(args[1]) == ScalarKind::I32);
    CHECK(std::get<ScalarKind>(args[2]) == ScalarKind::F32);
    CHECK(std::get<ScalarKind>(args[3]) == ScalarKind::I64);
    CHECK(std::get<ScalarKind>(args[4]) == ScalarKind::Index);
    const auto &inout = std::get<TensorArgument>(args[5]);
    CHECK(inout.access == TensorAccess::ReadWrite);
    CHECK(inout.element == "ui16");
    CHECK(inout.shape.empty());
    const auto &output = std::get<TensorArgument>(args[6]);
    CHECK(output.access == TensorAccess::WriteOnly);
    CHECK(output.element == "i8");
  }
}

TEST_CASE_METHOD(LayoutFixture,
                 "Flow preserves tensor integer signedness and precision",
                 "[iree][layout]") {
  for (const char *kind : {"i1", "i8", "i16", "i32", "i64", "ui8", "ui16",
                           "ui32", "ui64", "f16", "bf16", "f32", "f64"}) {
    CAPTURE(kind);
    auto kernels = identify(std::string(R"mlir(
        flow.executable private @example {
          flow.executable.export public @body
          builtin.module {
            func.func @body(%a: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x)mlir") +
                            kind + ">>) { return } } }");
    REQUIRE(kernels.size() == 1);
    REQUIRE(kernels.front().arguments.size() == 1);
    const auto &arg = kernels.front().arguments.front();
    CHECK(std::get<TensorArgument>(arg).element == kind);
  }
}

TEST_CASE_METHOD(LayoutFixture, "Unsupported Flow argument types fail early",
                 "[iree][layout]") {
  for (const char *type :
       {"i4", "f80", "tensor<4xf32>",
        "!iree_tensor_ext.dispatch.tensor<readonly:tensor<4xi4>>",
        "!iree_tensor_ext.dispatch.tensor<readonly:tensor<si8>>"}) {
    CAPTURE(type);
    auto module = parse(std::string(R"mlir(
      flow.executable private @example {
        flow.executable.export public @body
        builtin.module { func.func @body(%a: )mlir") +
                        type + ") { return } } }");
    CHECK(failed(kashi::identifyKernels(*module)));
  }
}

TEST_CASE_METHOD(LayoutFixture,
                 "Stream uses independent binding and word ordinals",
                 "[iree][layout]") {
  KernelIdentity kernel{
      "example",
      "entry",
      "stable",
      {TensorArgument{"f32", TensorAccess::ReadOnly, {-1}}, ScalarKind::I32,
       TensorArgument{"f32", TensorAccess::WriteOnly, {-1}}, ScalarKind::I64}};
  auto module = parse(R"mlir(
    stream.executable private @example {
      builtin.module {
        func.func @stable(%n: i32, %a: !stream.binding {stream.alignment = 16 : index},
                          %lo: i32, %b: !stream.binding {stream.alignment = 8 : i64},
                          %hi: i32) {
          %zero = arith.constant 0 : index
          %size = arith.index_cast %n : i32 to index
          %input = stream.binding.subspan %a[%zero] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<?xf32>>{%size}
          %output = stream.binding.subspan %b[%zero] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?xf32>>{%size}
          return
        }
      }
    }
  )mlir");
  REQUIRE(succeeded(kashi::collectStreamLayout(*module, kernel)));
  CHECK(kernel.alignments == std::vector<uint64_t>{16, 8});
  CHECK(kernel.constantWordCount() == 3);
}

TEST_CASE_METHOD(LayoutFixture,
                 "Stream layouts join by stable name across executables",
                 "[iree][layout]") {
  std::vector<KernelIdentity> kernels{
      {"a",
       "entry",
       "tensor",
       {TensorArgument{"i1", TensorAccess::ReadWrite, {4}}}},
      {"b", "entry", "scalar", {ScalarKind::Index, ScalarKind::F32}}};
  auto module = parse(R"mlir(
    stream.executable private @b {
      builtin.module { func.func @scalar(%lo: i32, %hi: i32, %z: i32) { return } }
    }
    stream.executable private @a {
      builtin.module {
        func.func @helper() { return }
        func.func @tensor(%a: !stream.binding) { return }
      }
    }
  )mlir");
  REQUIRE(succeeded(kashi::collectStreamLayout(*module, kernels)));
  CHECK(kernels[0].alignments == std::vector<uint64_t>{1});
  CHECK(kernels[0].constantWordCount() == 0);
  CHECK(kernels[1].alignments.empty());
  CHECK(kernels[1].constantWordCount() == 3);
}

TEST_CASE_METHOD(LayoutFixture, "Stream preserves positive alignment limits",
                 "[iree][layout]") {
  KernelIdentity kernel{"example",
                        "entry",
                        "stable",
                        {TensorArgument{"f32", TensorAccess::ReadOnly, {4}},
                         TensorArgument{"f32", TensorAccess::WriteOnly, {4}}}};
  auto module = parse(R"mlir(
    stream.executable private @example {
      builtin.module {
        func.func @stable(%a: !stream.binding {stream.alignment = 1 : i32},
                          %b: !stream.binding {stream.alignment = 4611686018427387904 : i64}) {
          return
        }
      }
    }
  )mlir");
  REQUIRE(succeeded(kashi::collectStreamLayout(*module, kernel)));
  CHECK(kernel.alignments == std::vector<uint64_t>{1, UINT64_C(1) << 62});
}

TEST_CASE_METHOD(LayoutFixture,
                 "Stream rejects malformed alignments and signatures",
                 "[iree][layout]") {
  KernelIdentity tensor{"example",
                        "entry",
                        "stable",
                        {TensorArgument{"f32", TensorAccess::ReadOnly, {4}}}};
  for (const char *alignment :
       {"3 : index", "0 : i32", "-8 : i64", "-2147483648 : i32",
        "-9223372036854775808 : i64", "8 : i16", "\"16\""}) {
    CAPTURE(alignment);
    rejectStream(std::string(R"mlir(
        stream.executable private @example {
          builtin.module { func.func @stable(%a: !stream.binding {stream.alignment = )mlir") +
                     alignment + "}) { return } } }",
                 tensor, "invalid stream.alignment");
  }
  rejectStream(R"mlir(
      stream.executable private @example {
        builtin.module { func.func private @stable(!stream.binding) }
      })mlir",
               tensor, "expected a defined, void Stream function");
  rejectStream(R"mlir(
      stream.executable private @example {
        builtin.module {
          func.func @stable(%a: !stream.binding) -> i32 {
            %zero = arith.constant 0 : i32
            return %zero : i32
          }
        }
      })mlir",
               tensor, "expected a defined, void Stream function");
  rejectStream(R"mlir(
      stream.executable private @example {
        builtin.module { func.func @stable(%a: !stream.binding, %n: i32) { return } }
      })mlir",
               tensor, "does not match Flow");
  rejectStream(R"mlir(
      stream.executable private @example {
        builtin.module { func.func @stable() { return } }
      })mlir",
               tensor, "does not match Flow");
  rejectStream(R"mlir(
      stream.executable private @example {
        builtin.module { func.func @stable(%a: i64) { return } }
      })mlir",
               tensor, "unsupported Stream argument");
  rejectStream("func.func @stable() { return }", tensor,
               "missing Stream function");
  rejectStream(R"mlir(
      stream.executable private @a { builtin.module { func.func @stable() { return } } }
      stream.executable private @b { builtin.module { func.func @stable() { return } } }
      )mlir",
               tensor, "ambiguous Stream function");
}

TEST_CASE_METHOD(LayoutFixture, "Stream rejects nonzero and dynamic offsets",
                 "[iree][layout]") {
  KernelIdentity tensor{
      "example",
      "entry",
      "stable",
      {TensorArgument{"f32", TensorAccess::ReadOnly, {4}}, ScalarKind::I32}};
  for (const char *expression :
       {"arith.constant 4 : index", "arith.index_castui %n : i32 to index",
        "arith.addi %word, %four : index", "arith.divui %word, %four : index",
        "arith.shli %word, %width : index",
        "arith.shli %four, %four : index"}) {
    CAPTURE(expression);
    rejectStream(std::string(R"mlir(
        stream.executable private @example {
          builtin.module {
            func.func @stable(%a: !stream.binding, %n: i32) {
              %four = arith.constant 4 : index
              %width = arith.constant 64 : index
              %word = arith.index_cast %n : i32 to index
              %offset = )mlir") +
                     expression + R"mlir(
              %input = stream.binding.subspan %a[%offset] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4xf32>>
              return
            }
          }
        })mlir",
                 tensor, "expected a zero Stream binding offset");
  }
}
} // namespace
