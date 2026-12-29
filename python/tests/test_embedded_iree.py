"""Exercise the private compiler without a compiler executable or CUDA device."""

import json
import os
import re
from pathlib import Path

import packed_effects_test_utils  # noqa: F401 -- process-wide test operator registration
import pytest
import torch
from gpu_test_utils import skip_iree_gpu_on_macos
from iree.compiler import ir
from kashi import _native
from kashi.iree_backend import compile_iree_fx


def test_parse_error_does_not_poison_next_invocation(tmp_path):
    """A failed parse leaves the next compiler invocation usable."""
    bad = tmp_path / "bad"
    bad.mkdir()
    with pytest.raises(RuntimeError, match="parse"):
        _native.compile_iree("module { invalid", str(bad), target="llvm-cpu")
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
        target="llvm-cpu",
    )
    assert "func.func @main" in (good / "driver.mlir").read_text()
    assert (good / "flow.mlir").is_file()
    assert (good / "kernel_manifest.json").is_file()
    assert not (good / "module.vmfb").exists()


def test_rocm_driver_only_graph_requires_no_gpu_or_target(tmp_path):
    """Driver-only ROCm graphs need neither a GPU nor ROCm code generation."""
    _native.compile_iree(
        "module { func.func @main() { return } }", str(tmp_path), target="rocm"
    )
    assert (tmp_path / "driver.mlir").is_file()
    assert not (tmp_path / "kernel_manifest.json").exists()
    assert not list(tmp_path.glob("kernel_*.hsaco"))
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
    assert not (tmp_path / "module.vmfb").exists()
    manifest = json.loads((tmp_path / "kernel_manifest.json").read_text())
    kernels = [kernel for exports in manifest.values() for kernel in exports.values()]
    assert kernels
    for kernel in kernels:
        image = tmp_path / kernel["file"]
        assert image.suffix == ".hsaco"
        assert image.read_bytes().startswith(b"\x7fELF")
        assert kernel["entry"]


def _packed_rope_metadata_graph(captured, metadata):
    """Restore historical shape consumers without Dynamo folding them away.

    A normalized [T,2,16] tensor is flattened to [T,32], queried for its
    shape, then viewed back into heads by decomposed rotary. The saved shape
    restores the rotated output, just as the old decomposition did. Leaving
    that real metadata user on the intermediate flat tensor used to prevent
    inverse-view removal and consequently strand RMS normalization.
    """
    from kashi.decompose import decompose_custom_ops
    from kashi.importer import _normalize

    if metadata == "clean":
        return _normalize(captured, decompose_custom_ops=True)
    normalized = _normalize(captured)
    graph = normalized.graph
    rotary = next(
        node
        for node in graph.nodes
        if isinstance(node.target, torch._ops.OpOverload)
        and node.target._schema.name in ("kashi::mrope", "vllm_ir::rotary_embedding")
    )
    shapes = []
    with graph.inserting_before(rotary):
        for flat, dim in zip(rotary.args[1:3], (-1, 1), strict=True):
            assert flat.target is torch.ops.aten.view.default
            assert flat.args[0].meta["val"].ndim == 3
            value = flat.meta["val"]
            if metadata == "full-shape":
                size = graph.call_function(torch.ops.aten.size.default, (flat,))
                size.meta["val"] = torch.Size(value.shape)
            elif metadata == "head-dim":
                # This user is already on normalized heads: inverse-view size
                # rewriting cannot remove it, so normalization sinking must
                # itself retarget the metadata to the shape-equivalent input.
                heads = flat.args[0]
                size = graph.call_function(torch.ops.aten.size.int, (heads, 0))
                size.meta["val"] = heads.meta["val"].shape[0]
            else:
                size = graph.call_function(torch.ops.aten.size.int, (flat, dim))
                size.meta["val"] = value.shape[dim]
            shapes.append(size)
    decompose_custom_ops(graph)
    (output,) = graph.find_nodes(op="output")
    for rotated, size in zip(output.args[0][:2], shapes, strict=True):
        assert rotated.target is torch.ops.aten.view.default
        # Replace the decomposition's existing output-restoration view, not
        # an extra identity op. Its FakeTensor shape/layout remain unchanged.
        shape = (
            size
            if metadata == "full-shape"
            else [size, rotated.meta["val"].shape[1]]
            if metadata == "head-dim"
            else [-1, size]
        )
        rotated.args = (rotated.args[0], shape)
    # Returning the metadata also detects a rewrite that confuses [T,32]
    # with its shape-equivalent, but differently ranked, [T,2,16] source.
    output.args = ((*output.args[0], *shapes),)
    normalized.recompile()
    return normalized


def _packed_attention_reference(inputs, kind, geometry):
    """Independent per-head RMS normalization and opposite-half rotation."""
    packed, qw, kw, positions, cache = inputs
    q_heads, k_heads, head_size = geometry
    tokens = packed.shape[0]
    q_width, k_width = q_heads * head_size, k_heads * head_size
    q_gate = packed[:, : 2 * q_width].reshape(tokens, q_heads, 2 * head_size)
    raw_q = q_gate[..., :head_size]
    raw_k = packed[:, 2 * q_width : 2 * q_width + k_width].view(
        tokens, k_heads, head_size
    )
    normalized = []
    for heads, weight in ((raw_q, qw), (raw_k, kw)):
        wide = heads.float()
        variance = (wide * wide).sum(-1, keepdim=True) / head_size
        unit = wide / torch.sqrt(variance + 1e-6)
        if kind == "ordinary":
            # vLLM rounds the unit vector before applying its signed weight.
            scaled = unit.to(weight.dtype) * weight
        else:
            scaled = unit * (weight.float() + 1.0)
        normalized.append(scaled.to(torch.bfloat16))

    half = cache.shape[1] // 2
    if kind == "ordinary":
        table = cache[positions[:tokens]]
        cos, sin = table[:, :half], table[:, half:]
    else:
        # Independent mappings for interleaved [2,1,1], [4,2,2], and
        # [16,8,8] sections. The profile case uses all three axes for its
        # first 24 pairs and time alone for its final eight pairs.
        axes = {
            4: (0, 1, 2, 0),
            8: (0, 1, 2, 0, 1, 2, 0, 0),
            32: (0, 1, 2) * 8 + (0,) * 8,
        }[half]
        cos = torch.stack(
            [cache[positions[axis], pair] for pair, axis in enumerate(axes)], -1
        )
        sin = torch.stack(
            [cache[positions[axis], half + pair] for pair, axis in enumerate(axes)],
            -1,
        )
    cos, sin = cos[:, None, :], sin[:, None, :]
    rotated = []
    for heads, width in zip(normalized, (q_width, k_width), strict=True):
        first, second = heads[..., :half], heads[..., half : 2 * half]
        result = torch.cat(
            (
                first * cos - second * sin,
                second * cos + first * sin,
                heads[..., 2 * half :],
            ),
            -1,
        )
        rotated.append(result.reshape(tokens, width))
    return (
        (
            *rotated,
            packed[:, 2 * q_width + k_width :],
            q_gate[..., head_size:].reshape(tokens, q_width),
        ),
        normalized,
        (raw_q, raw_k),
    )


_CUDA_PREFILL = pytest.param(
    "cuda",
    5,
    id="cuda",
    marks=[pytest.mark.cuda, pytest.mark.cuda_codegen_only, skip_iree_gpu_on_macos],
)


@pytest.mark.parametrize(
    "target,tokens",
    [
        pytest.param("llvm-cpu", 5, id="llvm-cpu-prefill"),
        pytest.param("llvm-cpu", 1, id="llvm-cpu-decode"),
        _CUDA_PREFILL,
        pytest.param(
            "rocm",
            5,
            id="rocm",
            marks=pytest.mark.skipif(
                not torch.version.hip
                and os.environ.get("KASHI_TEST_ROCM_COMPILER") != "1",
                reason="ROCm-enabled embedded compiler required",
            ),
        ),
    ],
)
@pytest.mark.parametrize("kind", ["partial-mrope", "full-mrope", "ordinary"])
@pytest.mark.parametrize(
    "metadata", ["clean", "full-shape", "constant-dim", "head-dim"]
)
@pytest.mark.usefixtures("isolated_dynamo")
def test_packed_rms_norm_and_rope_share_segments(
    tmp_path, monkeypatch, kind, target, tokens, metadata
):
    """Preserve clean fusion and exercise flat/head metadata on both Q/K norms."""
    _check_packed_rms_norm_and_rope(
        tmp_path, monkeypatch, kind, target, tokens, metadata
    )


@pytest.mark.parametrize(
    "target,tokens",
    [
        pytest.param("llvm-cpu", 5, id="llvm-cpu-prefill"),
        pytest.param("llvm-cpu", 1, id="llvm-cpu-decode"),
        _CUDA_PREFILL,
        pytest.param(
            "rocm",
            5,
            id="rocm-gfx942",
            marks=pytest.mark.skipif(
                not torch.version.hip
                and os.environ.get("KASHI_TEST_ROCM_COMPILER") != "1",
                reason="ROCm-enabled embedded compiler required",
            ),
        ),
    ],
)
@pytest.mark.usefixtures("isolated_dynamo")
def test_profile_packed_rms_norm_and_rope_share_dispatches(
    tmp_path, monkeypatch, target, tokens
):
    """Exercise the profiled Q24/K4, D256, R64 packed-attention geometry.

    The 14,336-column projection contains 12,288 query/gate, 1,024 key,
    and 1,024 value columns. CPU executes both prefill and decode; CUDA and
    ROCm cross-compilation check fusion without requiring a GPU.
    """
    _check_packed_rms_norm_and_rope(
        tmp_path,
        monkeypatch,
        "partial-mrope",
        target,
        tokens,
        "full-shape",
        geometry=(24, 4, 256),
        partial_rotary_dim=64,
        rocm_target="gfx942",
    )


def _check_packed_rms_norm_and_rope(
    tmp_path,
    monkeypatch,
    kind,
    target,
    tokens,
    metadata,
    *,
    geometry=(2, 2, 16),
    partial_rotary_dim=8,
    rocm_target="gfx950",
):
    """Fuse both packed Q/K norms with partner reads, including shape users.

    Packed K rows are separated by the projection's full feature width, so
    prefill's strided FP32 conversion must remain in the driver while its
    normalization sinks beside rotation. Decode's single row can be dense.
    Full-shape and dimension queries deliberately retain the historical flat
    normalized intermediate; head-dim queries normalized heads directly and
    clean preserves the current decomposition case. CPU executes prefill and
    decode and bounds numerical error; CUDA/ROCm cases only cross-compile.
    Live opaque weight reads and a zero-result writer of a fresh buffer must
    not make unrelated packed inputs or normalization weights look mutable.
    """
    import vllm.model_executor.layers.rotary_embedding.mrope  # noqa: F401
    from kashi.importer import import_fx
    from kashi.iree_backend import _rocm_linker_path, compile_iree_fx
    from kashi.iree_reassembly import IreeKernel
    from vllm import ir as vllm_ir

    q_heads, k_heads, head_size = geometry
    q_width, k_width = q_heads * head_size, k_heads * head_size
    packed_width = 2 * q_width + 2 * k_width
    rotary_dim = partial_rotary_dim if kind == "partial-mrope" else head_size
    half = rotary_dim // 2
    sections = (half // 2, half // 4, half // 4)

    class PackedCaptured(Exception):
        pass

    def capture(graph, _inputs):
        captures.append(graph)
        if target != "llvm-cpu":
            raise PackedCaptured
        prepared = _packed_rope_metadata_graph(graph, metadata)
        compilation = compile_iree_fx(prepared, output_dir=tmp_path)
        compilations.append(compilation)

        def execute(*args):
            # Let Dynamo supply the captured graph's real ABI, including
            # lifted symbolic dimensions, rather than passing model inputs
            # directly to a graph with a different placeholder ordering.
            result = compilation.graph(*args)
            executions.append(result)
            return result[:5]

        return execute

    def norm(x, weight):
        if kind == "ordinary":
            return vllm_ir.ops.rms_norm(x, weight, 1e-6)
        wide = x.to(torch.float32)
        inverse = torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + 1e-6)
        return (wide * inverse * (weight.to(torch.float32) + 1.0)).to(torch.bfloat16)

    def attention_inputs(packed, qw, kw, positions, cache):
        weight = torch.ops.kashi_packed_effects.read_weights(qw, kw)
        opaque_out = torch.empty_like(weight)
        # Only opaque_out is written; packed and both original weights remain
        # read-only even though all of them participate in opaque calls.
        torch.ops.kashi_packed_effects.write(packed, weight, opaque_out)
        q_gate, k, v = packed.split([2 * q_width, k_width, k_width], dim=-1)
        q, gate = q_gate.view(-1, q_heads, 2 * head_size).chunk(2, dim=-1)
        q = norm(q.reshape(-1, q_width).view(-1, q_heads, head_size), qw).view(
            -1, q_width
        )
        k = norm(k.view(-1, k_heads, head_size), kw).view(-1, k_width)
        if kind == "ordinary":
            q, k = vllm_ir.ops.rotary_embedding.maybe_inplace(
                positions, q, k, head_size, cache, True
            )
        else:
            torch.ops.vllm.mrope(
                positions, q, k, cache, head_size, rotary_dim, *sections, True, True
            )
        return q, k, v, gate.reshape(-1, q_width), opaque_out

    features = torch.arange(tokens * packed_width, dtype=torch.float32).reshape(
        tokens, packed_width
    )
    packed = (
        torch.sin(features * 0.17)
        + 0.4 * torch.cos(features * 0.07)
        + features.remainder(11) * 0.11
    ).to(torch.bfloat16)
    positions = (
        torch.tensor([2, 7, 1, 13, 4, 9, 6])[: tokens + 2]
        if kind == "ordinary"
        else torch.tensor([[2, 7, 1, 13, 4], [11, 3, 9, 0, 6], [5, 14, 4, 8, 12]])[
            :, :tokens
        ]
    )
    frequencies = torch.arange(half, dtype=torch.float32)[None, :]
    angles = (
        torch.arange(32, dtype=torch.float32)[:, None] * (0.11 + frequencies * 0.07)
        + frequencies * 0.13
        + 0.21
    )
    inputs = (
        packed,
        torch.linspace(-2.25, 0.75, head_size).to(torch.bfloat16),
        torch.linspace(0.5, -2.0, head_size).to(torch.bfloat16),
        positions,
        torch.cat((angles.cos(), angles.sin()), -1).to(torch.bfloat16),
    )
    torch._dynamo.mark_static(inputs[0], 1)
    torch._dynamo.mark_static(inputs[4])
    if kind != "ordinary":
        torch._dynamo.mark_static(inputs[3], 0)
    for weight in inputs[1:3]:
        torch._dynamo.mark_static(weight)
    captures, compilations, executions = [], [], []
    compiled = torch.compile(
        attention_inputs, backend=capture, fullgraph=True, dynamic=True
    )
    if target == "llvm-cpu":
        monkeypatch.setenv("KASHI_IREE_EXECUTION", "native")
        # Architecture dimensions are fixed even when the token count is dynamic.
        with torch._dynamo.config.patch(specialize_int=True):
            compiled(*inputs)
        (compilation,) = compilations
        artifacts = compilation.artifact_dir
        assert compilation.execution_mode == "native"
        assert any(
            isinstance(node.target, IreeKernel)
            for node in compilation.graph.graph.nodes
        )
    else:
        with (
            torch._dynamo.config.patch(specialize_int=True),
            pytest.raises(Exception, match="PackedCaptured"),
        ):
            compiled(*inputs)
        (captured,) = captures
        graph = _packed_rope_metadata_graph(captured, metadata)
        imported = import_fx(graph)
        target_options = (
            {"cuda_target": "sm_80"}
            if target == "cuda"
            else {"rocm_target": rocm_target}
        )
        with _rocm_linker_path(target == "rocm"):
            _native.compile_iree(
                imported.module.operation.get_asm(enable_debug_info=True),
                str(tmp_path),
                target=target,
                **target_options,
            )
        artifacts = tmp_path
    partitioned = ir.Module.parse(
        (artifacts / "partitioned.mlir").read_text(), ir.Context()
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
    driver = (artifacts / "driver.mlir").read_text()
    if tokens > 1:
        assert "torch.aten._to_copy" in driver
    assert "torch.aten.mean.dim" not in driver

    def walk(operation):
        yield operation
        for region in operation.regions:
            for block in region.blocks:
                for child in block.operations:
                    yield from walk(child.operation)

    flow = ir.Module.parse((artifacts / "flow.mlir").read_text(), ir.Context())
    # Equal-shaped Q and K can dispatch the same fused kernel twice in decode.
    # Resolve each call so a separate norm and rotary kernel cannot count as fused.
    functions = {}
    entries = []
    for op in flow.body.operations:
        if op.operation.name == "flow.executable":
            executable = ir.StringAttr(op.attributes["sym_name"]).value
            for function in walk(op.operation):
                if function.name == "func.func":
                    name = ir.StringAttr(function.attributes["sym_name"]).value
                    functions[executable, name] = function
        elif op.operation.name == "util.func":
            for dispatch in walk(op.operation):
                if dispatch.name == "flow.dispatch":
                    (entry,) = ir.ArrayAttr(dispatch.attributes["entry_points"])
                    entries.append(tuple(ir.SymbolRefAttr(entry).value))
    kernels = [functions[entry] for entry in entries]
    reductions = [kernel for kernel in kernels if '"reduction"' in str(kernel)]
    assert len(reductions) == 2
    for kernel in reductions:
        assert {"tensor.extract", "math.rsqrt"} <= {op.name for op in walk(kernel)}
    if target in ("cuda", "rocm"):
        # Constant channel indices/masks must be scalarized into their consumers,
        # not exported by Q for K or emitted as standalone GPU setup dispatches.
        # Every remaining kernel either gathers position factors or fuses a head's
        # reduction with rotary partner/factor reads.
        assert all(any(op.name == "tensor.extract" for op in walk(k)) for k in kernels)
        if kind != "ordinary":
            # Both compact factors must be emitted together, rather than writing
            # position indices for a second gather dispatch to consume.
            lookups = [kernel for kernel in kernels if kernel not in reductions]
            assert len(lookups) == 1
            assert sum(op.name == "tensor.extract" for op in walk(lookups[0])) == 2
            assert not re.search(r"writeonly:tensor<[^>]*i64>", str(lookups[0]))
        if target == "rocm":
            assert list(artifacts.glob("kernel_*.hsaco"))
        return

    expected, normalized, raw = _packed_attention_reference(inputs, kind, geometry)
    (actual,) = executions
    for result, width in zip(actual[:2], (q_width, k_width), strict=True):
        assert result.shape == (tokens, width)
        assert result.dtype == torch.bfloat16
    torch.testing.assert_close(actual[:2], expected[:2], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual[2:4], expected[2:4], rtol=0, atol=0)
    # Returning the written buffer keeps both opaque calls live and verifies
    # genuine CPU mutation, independently of the packed Q/K reference.
    opaque_expected = (
        inputs[1].float()
        + 2.0 * inputs[2].float()
        + inputs[0].float().sum(0)[:head_size]
    )
    torch.testing.assert_close(actual[4], opaque_expected, rtol=0, atol=0)
    if kind == "partial-mrope":
        for result, heads, original in zip(actual[:2], normalized, raw, strict=True):
            tail = result.view_as(heads)[..., rotary_dim:]
            torch.testing.assert_close(
                tail, heads[..., rotary_dim:], rtol=2e-2, atol=2e-2
            )
            assert not torch.allclose(
                tail, original[..., rotary_dim:], rtol=2e-2, atol=2e-2
            )
    if metadata == "full-shape":
        assert tuple(actual[5]) == (tokens, q_width)
        assert tuple(actual[6]) == (tokens, k_width)
    elif metadata == "constant-dim":
        assert actual[5:] == (q_width, k_width)
    elif metadata == "head-dim":
        assert actual[5:] == (tokens, tokens)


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
    _native.compile_iree(assembly, str(tmp_path), target="llvm-cpu")
    for artifact in ("partitioned.mlir", "driver.mlir"):
        text = (tmp_path / artifact).read_text()
        module = ir.Module.parse(text, ir.Context())
        assert module.operation.verify()
        assert 'loc("fixture.py":7:3)' in text
        assert "0x040000000000803f000080bf00000040000000c0" in text.lower()


@pytest.mark.parametrize("chain", [False, True], ids=["identity", "chain-and-slice"])
def test_native_compiler_eliminates_redundant_resizes_on_cpu(tmp_path, chain):
    from functools import partial

    from kashi.iree_cpu import create_cpu_kernel
    from kashi.iree_reassembly import flow_segment_handlers
    from kashi.mlir_to_fx import rebuild_fx

    assembly = """module {
      func.func @main(%input: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
        %zero = torch.constant.int 0
        %x = torch.aten.clone %input, %zero : !torch.vtensor<[4],f32>, !torch.int -> !torch.vtensor<[4],f32>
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
    _native.compile_iree(assembly, str(tmp_path), target="llvm-cpu")
    artifacts = "\n".join(
        (tmp_path / artifact).read_text()
        for artifact in ("partitioned.mlir", "driver.mlir")
    )
    assert artifacts.count("torch.aten.view") == int(chain)
    assert "torch.aten.reshape" not in artifacts
    assert "torch.aten.slice.Tensor" not in artifacts
    handlers = flow_segment_handlers(
        (tmp_path / "flow.mlir").read_text(),
        device="cpu",
        kernel_factory=partial(create_cpu_kernel, artifact_dir=tmp_path),
    )
    driver = ir.Module.parse((tmp_path / "driver.mlir").read_text(), ir.Context())
    run = rebuild_fx(driver, segment_handlers=handlers)
    for x in (torch.tensor([1.0, -2.0, 3.0, -4.0]), torch.arange(4.0)):
        torch.testing.assert_close(run(x), -x)


def test_symbolic_views_preserve_independent_inputs(tmp_path):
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
    compiled = compile_iree_fx(graph, output_dir=tmp_path)
    driver = (compiled.artifact_dir / "driver.mlir").read_text()
    partitioned = (compiled.artifact_dir / "partitioned.mlir").read_text()
    assert ("!torch.vtensor<[?,128,32],f32>" not in driver + partitioned) == (
        case == "bound"
    )

    run = compiled.graph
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
