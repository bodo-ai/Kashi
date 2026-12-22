"""Exercise the private compiler without a compiler executable or CUDA device."""

import os
from pathlib import Path

import pytest
import torch
from iree.compiler import ir
from kashi import _native
from partition_test_utils import read_partition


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
    assert not (good / "driver.mlir").exists()
    _, _, segments = read_partition(good)
    assert set(segments) == {"segment_0"}
    flow = ir.Module.parse((good / "flow.mlir").read_text(), ir.Context())
    functions = {
        ir.StringAttr(op.attributes["sym_name"]).value
        for op in flow.body.operations
        if op.operation.name in {"func.func", "util.func"}
    }
    assert "segment_0" in functions and "main" not in functions


def test_rocm_retained_graph_requires_no_gpu_or_target(tmp_path):
    """Fully retained ROCm graphs need neither a GPU nor ROCm code generation."""
    _native.compile_iree(
        "module { func.func @main() { return } }", str(tmp_path), target="rocm"
    )
    _, _, segments = read_partition(tmp_path)
    assert not segments
    assert not (tmp_path / "driver.mlir").exists()
    assert not (tmp_path / "flow.mlir").exists()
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


def test_partition_preserves_resource_payload_and_source_location(tmp_path):
    """The partition snapshot retains resource bytes and source locations."""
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
    text = (tmp_path / "partitioned.mlir").read_text()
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
    _, main, segments = read_partition(tmp_path)
    names = [
        op.operation.name
        for block in (main, *segments.values())
        for op in block.operations
    ]
    assert names.count("torch.aten.view") == int(chain)
    assert "torch.aten.reshape" not in names
    assert "torch.aten.slice.Tensor" not in names
    if chain:
        assert any(op.operation.name == "torch.aten.view" for op in main.operations)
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
    _module, main, _ = read_partition(compiled.artifact_dir)
    assert all(
        str(value.type) != "!torch.vtensor<[2,?,2,2],f32>"
        for op in main.operations
        for value in op.results
    )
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
    partitioned, main, segments = read_partition(tmp_path)
    intermediate = any(
        str(value.type) == "!torch.vtensor<[?,128,32],f32>"
        for block in (main, *segments.values())
        for op in block.operations
        for value in op.results
    )
    assert intermediate == (case != "bound")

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
        partitioned,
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
