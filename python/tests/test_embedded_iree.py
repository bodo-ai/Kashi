"""Exercise the private compiler without a compiler executable or CUDA device."""

import os
import re
from pathlib import Path

import pytest
import torch
from gpu_test_utils import skip_iree_gpu_on_macos
from iree.compiler import ir
from kashi import _native


def test_parse_error_does_not_poison_next_invocation(tmp_path):
    """A failed parse leaves the next compiler invocation usable."""
    bad = tmp_path / "bad"
    bad.mkdir()
    with pytest.raises(RuntimeError, match="parse"):
        _native.compile_iree("module { invalid", str(bad), target="vmvx")
    assert "error" in (bad / "iree-compile.log").read_text()

    good = tmp_path / "good"
    good.mkdir()
    _native.compile_iree(
        """module {
          func.func @main(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
            %y = torch.aten.relu %x : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
            return %y : !torch.vtensor<[4],f32>
          }
        }""",
        str(good),
        target="vmvx",
    )
    assert "func.func @main" in (good / "driver.mlir").read_text()
    assert (good / "flow.mlir").is_file()


def test_rocm_driver_only_graph_requires_no_gpu_or_target(tmp_path):
    """Driver-only ROCm graphs need neither a GPU nor ROCm code generation."""
    _native.compile_iree(
        "module { func.func @main() { return } }", str(tmp_path), target="rocm"
    )
    assert (tmp_path / "driver.mlir").is_file()
    assert not (tmp_path / "module.vmfb").exists()


@pytest.mark.skipif(
    not torch.version.hip and os.environ.get("KASHI_TEST_ROCM_COMPILER") != "1",
    reason="ROCm-enabled embedded compiler required",
)
def test_rocm_compiler_emits_hsaco_without_system_rocm(tmp_path, monkeypatch):
    """The embedded ROCm compiler must find its packaged device bitcode."""
    from iree.compiler.tools.binaries import find_tool

    # The private C++ entry point has no Python backend to expose IREE's linker.
    monkeypatch.setenv(
        "PATH", str(Path(find_tool("iree-lld")).parent), prepend=os.pathsep
    )
    _native.compile_iree(
        """module {
          func.func @main(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
            %y = torch.aten.relu %x : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
            return %y : !torch.vtensor<[4],f32>
          }
        }""",
        str(tmp_path),
        target="rocm",
        rocm_target="gfx942",
    )
    assert (tmp_path / "module.vmfb").is_file()
    assert list(tmp_path.glob("kernel_*.hsaco"))


@pytest.mark.parametrize(
    "target",
    [
        "llvm-cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.cuda,
                pytest.mark.cuda_codegen_only,
                skip_iree_gpu_on_macos,
            ],
        ),
        pytest.param(
            "rocm",
            marks=pytest.mark.skipif(
                not torch.version.hip
                and os.environ.get("KASHI_TEST_ROCM_COMPILER") != "1",
                reason="ROCm-enabled embedded compiler required",
            ),
        ),
    ],
)
@pytest.mark.parametrize("kind", ["partial-mrope", "full-mrope", "ordinary"])
def test_packed_rms_norm_and_rope_share_segments(tmp_path, kind, target):
    """Keep normalization beside rotary consumers on CPU and GPU targets.

    The packed [T,128] input stores query/gate, key, and value features in
    adjacent column ranges; T counts tokens. K's 32-feature rows still start
    128 elements apart, so its BF16-to-FP32 conversion reads noncontiguous data
    and stays in the driver. Its normalization must nevertheless move past
    factor preparation into the segment that rotates its channels. Across all
    targets, the dispatch checks below require normalization and rotary partner
    reads together, avoiding an intermediate normalized-head tensor.
    """
    import vllm.model_executor.layers.rotary_embedding.mrope  # noqa: F401
    from kashi.importer import import_fx
    from kashi.iree_backend import _rocm_linker_path
    from vllm import ir as vllm_ir

    class PackedCaptured(Exception):
        pass

    def capture(graph, _inputs):
        captures.append(graph)
        raise PackedCaptured

    def norm(x, weight):
        if kind == "ordinary":
            return vllm_ir.ops.rms_norm(x, weight, 1e-6)
        wide = x.to(torch.float32)
        inverse = torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + 1e-6)
        return (wide * inverse * (weight.to(torch.float32) + 1.0)).to(torch.bfloat16)

    def attention_inputs(packed, qw, kw, positions, cache):
        q_gate, k, v = packed.split([64, 32, 32], dim=-1)
        q, gate = q_gate.view(-1, 2, 32).chunk(2, dim=-1)
        q = norm(q.reshape(-1, 32).view(-1, 2, 16), qw).view(-1, 32)
        k = norm(k.view(-1, 2, 16), kw).view(-1, 32)
        if kind == "ordinary":
            q, k = vllm_ir.ops.rotary_embedding.maybe_inplace(
                positions, q, k, 16, cache, True
            )
        elif kind == "full-mrope":
            torch.ops.vllm.mrope(positions, q, k, cache, 16, 16, 4, 2, 2, True, True)
        else:
            torch.ops.vllm.mrope(positions, q, k, cache, 16, 8, 2, 1, 1, True, True)
        return q, k, v, gate.reshape(-1, 32)

    inputs = (
        torch.empty(5, 128, dtype=torch.bfloat16),
        torch.empty(16, dtype=torch.bfloat16),
        torch.empty(16, dtype=torch.bfloat16),
        torch.arange(7) if kind == "ordinary" else torch.zeros(3, 5, dtype=torch.int64),
        torch.empty(32, 8 if kind == "partial-mrope" else 16, dtype=torch.bfloat16),
    )
    torch._dynamo.mark_static(inputs[0], 1)
    torch._dynamo.mark_static(inputs[4])
    if kind != "ordinary":
        torch._dynamo.mark_static(inputs[3], 0)
    for weight in inputs[1:3]:
        torch._dynamo.mark_static(weight)
    captures = []
    torch._dynamo.reset()
    with pytest.raises(Exception, match="PackedCaptured"):
        torch.compile(attention_inputs, backend=capture, fullgraph=True, dynamic=True)(
            *inputs
        )
    (graph,) = captures
    imported = import_fx(graph, decompose_custom_ops=True)
    target_options = (
        {"cuda_target": "sm_80"}
        if target == "cuda"
        else {"rocm_target": "gfx950"}
        if target == "rocm"
        else {}
    )
    with _rocm_linker_path(target == "rocm"):
        _native.compile_iree(
            str(imported.module), str(tmp_path), target=target, **target_options
        )
    partitioned = ir.Module.parse(
        (tmp_path / "partitioned.mlir").read_text(), ir.Context()
    )
    normalizations = 0
    for function in partitioned.body.operations:
        operations = [
            op.operation.name for op in function.regions[0].blocks[0].operations
        ]
        count = operations.count("torch.aten.mean.dim")
        if count:
            normalizations += count
            assert "torch.aten.index_select" in operations
            assert "torch.aten.add.Tensor" in operations
    assert normalizations == 2
    flow = (tmp_path / "flow.mlir").read_text()
    # A reduction and partner extraction in the same dispatch prove the
    # normalized head is not materialized just to read its rotary partner.
    kernels = flow.split("flow.executable private ")[1:]
    fused = [
        k
        for k in kernels
        if '"reduction"' in k and "tensor.extract" in k and "math.rsqrt" in k
    ]
    assert len(fused) == 2
    if target == "rocm":
        # Constant channel indices/masks must be scalarized into their consumers,
        # not exported by Q for K or emitted as standalone GPU setup dispatches.
        # Every remaining kernel either gathers position factors or fuses a head's
        # reduction with rotary partner/factor reads.
        assert all("tensor.extract" in kernel for kernel in kernels)
        if kind != "ordinary":
            # Both compact factors must be emitted together, rather than writing
            # position indices for a second gather dispatch to consume.
            lookups = [kernel for kernel in kernels if '"reduction"' not in kernel]
            assert len(lookups) == 1
            assert lookups[0].count("tensor.extract") == 2
            assert not re.search(r"writeonly:tensor<[^>]*i64>", lookups[0])
        assert list(tmp_path.glob("kernel_*.hsaco"))


def test_partition_preserves_resource_payload_and_source_location(tmp_path):
    """Both partition artifacts retain resource bytes and source locations."""
    assembly = """
module {
  func.func @main() -> !torch.vtensor<[4],f32> {
    %x = torch.vtensor.literal(dense_resource<weights> : tensor<4xf32>) : !torch.vtensor<[4],f32> loc("fixture.py":7:3)
    %y = torch.aten.relu %x : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    return %y : !torch.vtensor<[4],f32>
  }
}
{-#
  dialect_resources: { builtin: { weights: "0x040000000000803f000080bf00000040000000c0" } }
#-}
"""
    _native.compile_iree(assembly, str(tmp_path), target="vmvx")
    for artifact in ("partitioned.mlir", "driver.mlir"):
        text = (tmp_path / artifact).read_text()
        module = ir.Module.parse(text, ir.Context())
        assert module.operation.verify()
        assert 'loc("fixture.py":7:3)' in text
        assert "0x040000000000803f000080bf00000040000000c0" in text.lower()


@pytest.mark.parametrize("chain", [False, True], ids=["identity", "chain-and-slice"])
def test_native_compiler_eliminates_redundant_resizes_on_cpu(tmp_path, chain):
    import iree.runtime as rt

    assembly = """module {
      func.func @main() -> !torch.vtensor<[4],f32> {
        %x = torch.vtensor.literal(dense<[1.0, -2.0, 3.0, -4.0]> : tensor<4xf32>) : !torch.vtensor<[4],f32>
        %zero = torch.constant.int 0
        %one = torch.constant.int 1
        %two = torch.constant.int 2
        %four = torch.constant.int 4
        %shape = torch.prim.ListConstruct %four : (!torch.int) -> !torch.list<int>
        %view = torch.aten.view %x, %shape : !torch.vtensor<[4],f32>, !torch.list<int> -> !torch.vtensor<[4],f32>
        %matrix = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
        %reshape = torch.aten.reshape %view, %matrix : !torch.vtensor<[4],f32>, !torch.list<int> -> !torch.vtensor<[2,2],f32>
        %flat = torch.aten.view %reshape, %shape : !torch.vtensor<[2,2],f32>, !torch.list<int> -> !torch.vtensor<[4],f32>
        %slice = torch.aten.slice.Tensor %flat, %zero, %zero, %four, %one : !torch.vtensor<[4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4],f32>
        %out = torch.aten.neg %slice : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
        return %out : !torch.vtensor<[4],f32>
      }
    }"""
    if not chain:
        start = assembly.index("        %matrix =")
        end = assembly.index("        %out =")
        assembly = (assembly[:start] + assembly[end:]).replace(
            "torch.aten.neg %slice", "torch.aten.neg %view"
        )
    _native.compile_iree(assembly, str(tmp_path), target="vmvx")
    artifacts = "\n".join(
        (tmp_path / artifact).read_text()
        for artifact in ("partitioned.mlir", "driver.mlir")
    )
    assert artifacts.count("torch.aten.view") == int(chain)
    assert "torch.aten.reshape" not in artifacts
    assert "torch.aten.slice.Tensor" not in artifacts
    if chain:
        # The surviving view runs in the driver, not the compiled segment.
        return

    config = rt.Config("local-task")
    module = rt.VmModule.copy_buffer(
        config.vm_instance, (tmp_path / "module.vmfb").read_bytes()
    )
    actual = rt.load_vm_module(module, config=config)["segment_0"]()
    torch.testing.assert_close(
        torch.from_numpy(actual.to_host()), torch.tensor([-1.0, 2.0, -3.0, 4.0])
    )


def test_symbolic_views_preserve_independent_inputs(tmp_path):
    from kashi.iree_backend import compile_iree_fx

    class Model(torch.nn.Module):
        def forward(self, x, y):
            source = x.view(2, -1, 4)
            base = source.clone(memory_format=torch.contiguous_format)
            return base.view(2, -1, 2, 2).view(2, -1, 4), y.clone(
                memory_format=torch.contiguous_format
            )

    model = Model()
    n = torch.export.Dim("n")
    graph = torch.export.export(
        model, (torch.zeros(2, 3, 4), torch.ones(3, 8)), dynamic_shapes=({1: n}, {0: n})
    ).graph_module
    compiled = compile_iree_fx(graph, output_dir=tmp_path)
    driver = (compiled.artifact_dir / "driver.mlir").read_text()
    assert "!torch.vtensor<[2,?,2,2],f32>" not in driver
    for rows in (0, 1, 5):
        x = torch.arange(rows * 8, dtype=torch.float32).reshape(2, rows, 4)
        y = torch.ones(rows + 1, 8)
        torch.testing.assert_close(compiled.graph(x, y), model(x, y))


@pytest.mark.parametrize("case", ["bound", "independent", "untrusted"])
def test_native_compiler_collapses_symbolic_view_chain_on_cpu(tmp_path, case):
    import iree.runtime as rt
    from kashi.importer import _import_fx
    from kashi.mlir_to_fx import rebuild_fx

    class Model(torch.nn.Module):
        def forward(self, x):
            source = x if case == "untrusted" else x.view(-1, 4096)
            if case == "bound":
                source = source.clone(memory_format=torch.contiguous_format)
            n = source.shape[0]
            base = source.clone(memory_format=torch.contiguous_format)
            return (-base.view(n, 128, 32).view(-1, 4096),)

    model = Model()
    n = torch.export.Dim("n")
    example = torch.zeros(2, 4096)
    graph = torch.export.export(
        model, (example,), dynamic_shapes=({0: n},)
    ).graph_module
    size = next(
        node for node in graph.graph.nodes if node.target is torch.ops.aten.sym_size.int
    )
    if case == "independent":
        with graph.graph.inserting_after(next(iter(graph.graph.nodes))):
            n = graph.graph.placeholder("n")
        # Deliberately retain the matching FX symbol on an independent input.
        n.meta.update(size.meta)
        size.replace_all_uses_with(n)
        graph.graph.erase_node(size)
        graph.recompile()
    elif case == "bound":
        clone = next(
            node
            for node in reversed(list(graph.graph.nodes))
            if node.target is torch.ops.aten.clone.default
        )
        # Keep the size query on the tensor that supplies the shape fact.
        source = clone.args[0]
        source.append(size)
        size.args = (source, 0)
        clone.kwargs = {**clone.kwargs, "self": source}
        clone.args = ()
        graph.recompile()
    imported = _import_fx(graph)
    _native.compile_iree(str(imported.module), str(tmp_path), target="vmvx")
    driver = (tmp_path / "driver.mlir").read_text()
    partitioned = (tmp_path / "partitioned.mlir").read_text()
    assert ("!torch.vtensor<[?,128,32],f32>" not in driver + partitioned) == (
        case == "bound"
    )

    config = rt.Config("local-task")
    module = rt.VmModule.copy_buffer(
        config.vm_instance, (tmp_path / "module.vmfb").read_bytes()
    )
    (segment,) = [
        name
        for name in module.function_names
        if name.startswith("segment_") and "$" not in name
    ]
    execute = rt.load_vm_module(module, config=config)[segment]

    def run_segment(x):
        return torch.from_numpy(execute(x.numpy()).to_host())

    def bind_segment(graph, args):
        return [graph.call_function(run_segment, tuple(args))]

    run = rebuild_fx(
        ir.Module.parse(driver, ir.Context()),
        imported.out_spec,
        segment_handlers={segment: bind_segment},
    )
    for n in (0, 1, 3):
        x = torch.arange(n * 4096, dtype=torch.float32).reshape(n, 4096)
        args = (x, n) if case == "independent" else (x,)
        torch.testing.assert_close(run(*args), model(x))
    if case == "independent":
        with pytest.raises(RuntimeError, match="invalid for input of size"):
            run(x, n + 1)
    if case == "untrusted":
        with pytest.raises(RuntimeError, match="invalid for input of size"):
            run(torch.zeros(3, 8192))
