"""Exercise one full-width Qwen3.8-27B GDN and full-attention layer end to end."""

import json
import re
import sys
from pathlib import Path

import gpu_test_utils
import pytest
import torch
from backend_spy import VLLM_BACKEND, VLLM_SPY
from vllm_test_utils import (
    QWEN_MAX_TOKENS,
    assert_no_weight_sized_copies,
    assert_outputs_match,
    generate_qwen38,
    generate_qwen38_reference,
    qwen38_prompts,
    run_aiter_test_in_subprocess,
)

pytestmark = pytest.mark.integration
_MIN_GPU_BYTES = 7 * 1024**3
_MIN_CPU_BYTES = 10 * 1024**3


def test_cpu_memory_guard_respects_nested_cgroup_limit(tmp_path, monkeypatch):
    """An ancestor's limit must stop a model that cannot fit in its cgroup."""
    from types import SimpleNamespace

    import psutil

    gib = 1024**3
    root = tmp_path / "cgroup"
    parent = root / "runner"
    child = parent / "job"
    child.mkdir(parents=True)
    (root / "memory.max").write_text("max")
    (root / "memory.current").write_text("0")
    (parent / "memory.max").write_text(str(10 * gib))
    (parent / "memory.current").write_text(str(2 * gib))
    (child / "memory.max").write_text(str(20 * gib))
    (child / "memory.current").write_text(str(1 * gib))
    membership = tmp_path / "membership"
    membership.write_text("0::/runner/job\n")
    real_path = Path

    def scoped_path(path):
        if path == "/proc/self/cgroup":
            return membership
        if path.startswith("/sys/fs/cgroup"):
            return root / path.removeprefix("/sys/fs/cgroup").lstrip("/")
        return real_path(path)

    monkeypatch.setattr(sys.modules[__name__], "Path", scoped_path)
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=40 * gib)
    )
    with pytest.raises(pytest.skip.Exception, match="at least 10 GiB"):
        _require_qwen38_cpu_memory()


def test_gpu_selection_returns_visible_ordinal_for_mig_devices(monkeypatch):
    """The ordinal, not the physical MIG identifier, is valid for device_ids."""
    from types import SimpleNamespace

    monkeypatch.setattr(torch.version, "cuda", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _: (_MIN_GPU_BYTES, _MIN_GPU_BYTES)
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(major=8, uuid=object()),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-first,MIG-second")
    assert (
        gpu_test_utils.select_gpu(min_free_bytes=_MIN_GPU_BYTES, min_cuda_major=8) == 0
    )


def test_gpu_selection_respects_vllm_memory_budget(monkeypatch):
    """A larger free byte count is unusable if vLLM's budget exceeds it."""
    from types import SimpleNamespace

    gib = 1024**3
    memory = [(10 * gib, 16 * gib), (8 * gib, 8 * gib)]
    monkeypatch.setattr(torch.version, "cuda", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: memory[index])
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(major=8)
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert (
        gpu_test_utils.select_gpu(min_free_bytes=_MIN_GPU_BYTES, min_cuda_major=8) == 1
    )


def test_gpu_selection_prefers_a_device_suitable_for_the_large_model(monkeypatch):
    """A session-stable device should not needlessly skip Qwen3.8 tests."""
    from types import SimpleNamespace

    gib = 1024**3
    memory = [(12 * gib, 14 * gib), (8 * gib, 8 * gib)]
    monkeypatch.setattr(torch.version, "cuda", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: memory[index])
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(major=(7, 8)[index]),
    )
    assert (
        gpu_test_utils.select_gpu(
            min_free_bytes=gib, preferred_free_bytes=7 * gib, preferred_cuda_major=8
        )
        == 1
    )


def test_gpu_guard_rechecks_the_selected_device(monkeypatch):
    """A device that lost memory must not run a model that no longer fits."""
    from types import SimpleNamespace

    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (6 * gib, 8 * gib))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index: SimpleNamespace(major=8)
    )
    with pytest.raises(pytest.skip.Exception, match="memory"):
        gpu_test_utils.require_gpu(1, min_free_bytes=7 * gib, min_cuda_major=8)


def _assert_hybrid_attention_layers(*, expect_fp8, expect_decode=True):
    """Check hybrid layers and real FP8 weights, plus observable Python calls.

    Decode graph replay bypasses the Python spy, so only graph cases replace
    its decode-count assertion with successful request-only replay observation.
    """
    assert len(VLLM_SPY.calls) == 1
    graph, rebuilt = VLLM_SPY.calls[0]
    assert rebuilt is not graph.forward
    nodes = list(graph.graph.nodes)
    gdn = [node for node in nodes if "gdn_attention_core" in str(node.target)]
    full_attention = [
        node for node in nodes if "unified_attention_with_output" in str(node.target)
    ]
    assert len(gdn) == 1, f"expected one GDN layer, found {len(gdn)}"
    assert len(full_attention) == 1, (
        f"expected one full-attention layer, found {len(full_attention)}"
    )
    assert nodes.index(gdn[0]) < nodes.index(full_attention[0])
    if expect_fp8:
        from vllm.scalar_type import scalar_types

        # vLLM converts block-scaled weights to FNUZ on MI300-series GPUs.
        fp8_tensor = any(
            isinstance(
                value := node.meta.get("val", node.meta.get("example_value")),
                torch.Tensor,
            )
            and value.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
            for node in nodes
        )
        # Marlin stores FP8 codes packed into int32 tensors on GPUs without
        # native FP8, so the operator's scalar type identifies that path.
        packed_fp8 = any(
            "marlin_gemm" in str(node.target)
            and node.kwargs.get("b_q_type_id") == scalar_types.float8_e4m3fn.id
            for node in nodes
        )
        assert fp8_tensor or packed_fp8, "expected FP8 weights or an FP8 Marlin GEMM"
    counts = set(VLLM_SPY.token_counts)
    lengths = [len(prompt["prompt_token_ids"]) for prompt in qwen38_prompts()]
    assert sum(lengths) in counts or set(lengths) <= counts
    if expect_decode:
        assert any(count in counts for count in range(1, len(lengths) + 1))


def _assert_live_silu_calls(graph):
    """Require both real MLP activations to contribute to the model output."""
    from kashi.decompose import bind_arguments
    from kashi.importer import _normalize
    from torch.utils import _pytree as pytree

    silu_targets = (torch.ops._C.silu_and_mul, torch.ops._C.silu_and_mul.default)
    original_calls = [
        node
        for node in graph.graph.nodes
        if node.op == "call_function" and node.target in silu_targets
    ]
    assert len(original_calls) == 2, "expected one supported SiLU call per MLP"
    # Functionalize SiLU itself before following its downstream consumers.
    normalized = _normalize(graph)
    calls = [
        node
        for node in normalized.graph.nodes
        if node.op == "call_function"
        and node.target is torch.ops.kashi.silu_and_mul.default
    ]
    assert len(calls) == 2
    live = set(normalized.graph.find_nodes(op="output"))
    for node in reversed(list(normalized.graph.nodes)):
        mutated = []
        if (
            node.op == "call_function"
            and isinstance(node.target, torch._ops.OpOverload)
            and node.target._schema.is_mutable
        ):
            for argument, value in zip(
                node.target._schema.arguments, bind_arguments(node), strict=True
            ):
                if argument.alias_info is not None and argument.alias_info.is_write:
                    mutated.extend(pytree.tree_leaves(value))
        # Native quantization and GEMMs write buffers instead of returning them.
        # A writer of a subsequently read buffer carries live input dependencies.
        if node in live or any(
            isinstance(value, torch.fx.Node) and value in live for value in mutated
        ):
            live.add(node)
            live.update(node.all_input_nodes)
    assert all(call in live for call in calls), "MLP SiLU calls must not be dead"


def _assert_silu_decomposition(compilation, *, decompose):
    """Check live compiler provenance and prevent native SiLU fallback."""
    from iree.compiler import ir

    silu_targets = (
        torch.ops._C.silu_and_mul,
        torch.ops._C.silu_and_mul.default,
        torch.ops.kashi.silu_and_mul.default,
    )
    escaped = [
        node
        for module in compilation.graph.modules()
        if isinstance(module, torch.fx.GraphModule)
        for node in module.graph.nodes
        if node.op == "call_function" and node.target in silu_targets
    ]
    assert len(escaped) == (0 if decompose else 2), (
        "decomposed SiLU must execute compiled code, not the original callable"
        if decompose
        else "native variant must retain both SiLU calls"
    )
    with ir.Context():
        partitioned = ir.Module.parse(
            (compilation.artifact_dir / "partitioned.mlir").read_text()
        )
        locations = []
        for function in partitioned.body.operations:
            if function.operation.name != "func.func":
                continue
            for block in function.regions[0].blocks:
                operations = list(block.operations)
                live = set(operations[-1].operation.operands)
                for operation in reversed(operations[:-1]):
                    operation = operation.operation
                    if any(result in live for result in operation.results):
                        live.update(operation.operands)
                        locations.append(str(operation.location))
        for index in range(2):
            tag = f"kashi.decomposed:_C.silu_and_mul#{index}"
            assert any(tag in location for location in locations) == decompose, (
                f"expected live compiled provenance {tag}: {decompose}"
            )


def _native_aiter_calls(graph):
    """Find the native CK boundary and reject generic/Triton FP8 GEMM fallback."""
    target = torch.ops.vllm.rocm_aiter_gemm_a8w8_blockscale
    nodes = [
        node
        for module in graph.modules()
        if isinstance(module, torch.fx.GraphModule)
        for node in module.graph.nodes
        if node.op == "call_function"
    ]
    calls = [node for node in nodes if node.target in (target, target.default)]
    assert calls, "native vllm.rocm_aiter_gemm_a8w8_blockscale is absent"
    assert not any(
        "triton" in str(node.target).lower()
        and any(name in str(node.target).lower() for name in ("gemm", "scaled_mm"))
        for node in nodes
    ), "native AITER GEMMs must not fall back to Triton"
    return calls


def _assert_fused_residual_rms_norm(compilation):
    """Require a real multi-result epilogue and RMS reduction in one Flow dispatch."""
    from iree.compiler import ir

    def operations(operation):
        yield operation
        for region in operation.regions:
            for block in region.blocks:
                for child in block.operations:
                    yield from operations(child.operation)

    with ir.Context():
        flow = ir.Module.parse(compilation.flow_ir.read_text())
        all_ops = list(operations(flow.operation))
        dispatches = [
            operation
            for operation in all_ops
            if operation.name == "flow.dispatch" and len(operation.results) >= 2
        ]
        for executable in all_ops:
            if executable.name != "flow.executable":
                continue
            name = ir.StringAttr(executable.attributes["sym_name"]).value
            if not any(
                f"@{name}::@" in str(dispatch.attributes["entry_points"])
                for dispatch in dispatches
            ):
                continue
            for function in operations(executable):
                if function.name != "func.func":
                    continue
                body = list(operations(function))
                epilogues = [
                    operation
                    for operation in body
                    if operation.name == "linalg.generic"
                    and len(operation.results) >= 2
                    and all(
                        "5120xbf16>" in str(result.type) for result in operation.results
                    )
                ]
                if (
                    epilogues
                    and any(
                        operation.name == "linalg.generic"
                        and "reduction" in str(operation.attributes["iterator_types"])
                        for operation in body
                    )
                    and any(operation.name == "math.rsqrt" for operation in body)
                ):
                    return
        raise AssertionError("no fused full-width residual/RMSNorm Flow dispatch")


def _assert_qk_fusions(compilation, source_graph, report_dir):
    """Fuse both Q/K paths despite the real model's opaque weight consumers."""
    from vllm.scalar_type import scalar_types

    driver = (compilation.artifact_dir / "driver.mlir").read_text()
    opaque_names = set(re.findall(r'torch\.operator "([^"]+)"', driver))
    assert any("gdn_attention_core" in name for name in opaque_names), (
        "the compiled driver must retain the model's opaque GDN call"
    )
    fp8_consumers = set()
    for node in source_graph.graph.nodes:
        if node.op != "call_function":
            continue
        target = node.target
        if isinstance(target, torch._ops.OpOverloadPacket):
            target = target.default
        if not isinstance(target, torch._ops.OpOverload):
            continue
        fp8_parameter = any(
            input_node.op == "placeholder"
            and isinstance(
                value := input_node.meta.get(
                    "val", input_node.meta.get("example_value")
                ),
                torch.Tensor,
            )
            and value.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
            for input_node in node.all_input_nodes
        )
        packed_fp8 = (
            "marlin_gemm" in str(node.target)
            and node.kwargs.get("b_q_type_id") == scalar_types.float8_e4m3fn.id
        )
        if fp8_parameter or packed_fp8:
            schema = target._schema
            name = "torch." + schema.name.replace("::", ".")
            if schema.overload_name:
                name += "." + schema.overload_name
            fp8_consumers.add(name)
    assert fp8_consumers & opaque_names, (
        "an actual FP8 parameter consumer must remain opaque in the driver"
    )

    counts = json.loads(
        (compilation.artifact_dir / "optimization-counts.json").read_text()
    )
    # The reduced model has one full-attention layer, with separate Q/K paths.
    for name in ("kashi-sink-rotary-normalization", "kashi-fuse-whole-head-rope"):
        assert counts[name] == 2, f"expected both Q/K paths to apply {name}: {counts}"
    (report,) = report_dir.glob("kashi-optimization-report-*.md")
    text = report.read_text()
    assert f"Artifacts: `{compilation.artifact_dir.resolve()}`" in text
    for name in ("kashi-sink-rotary-normalization", "kashi-fuse-whole-head-rope"):
        assert f"| {name} | 2 |" in text


def _compare(
    model_dir,
    compilation_config,
    *,
    expect_fp8,
    rtol=1e-4,
    atol=1e-5,
    gpu_device=None,
    unfused_fp8_activation=False,
    unfused_qk_norm_rope=False,
    fp8_gemm_backend="auto",
    decode_graph=False,
):
    """Compare bounded full-vocabulary fixed-prefix scores against native vLLM.

    AITER uses explicit Triton for its uncompiled reference with all other
    engine and activation-defusion settings unchanged; token parity is unused.
    """
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    model_options = {
        "gpu_device": gpu_device,
        "unfused_fp8_activation": unfused_fp8_activation,
        "unfused_qk_norm_rope": unfused_qk_norm_rope,
    }
    compiled = generate_qwen38(
        model_dir,
        compilation_config,
        record_generation=True,
        fp8_gemm_backend=fp8_gemm_backend,
        **model_options,
    )
    if decode_graph:
        assert compiled.cudagraph_replays > 0, (
            "decode requests never replayed a real GPU graph"
        )
    if fp8_gemm_backend == "aiter":
        reference = generate_qwen38_reference(model_dir, **model_options)
    else:
        reference = generate_qwen38(
            model_dir,
            CompilationConfig(
                mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
            ),
            fp8_gemm_backend=fp8_gemm_backend,
            **model_options,
        )
    _assert_hybrid_attention_layers(
        expect_fp8=expect_fp8, expect_decode=not decode_graph
    )
    assert_outputs_match(
        compiled,
        reference,
        num_prompts=len(qwen38_prompts()),
        max_tokens=QWEN_MAX_TOKENS,
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize(
    "mode, decompose, fp8_gemm_backend, decode_graph",
    [
        pytest.param(
            "fx",
            False,
            "auto",
            False,
            id="fx",
            marks=[pytest.mark.cuda, pytest.mark.rocm],
        ),
        pytest.param("cuda", False, "auto", False, id="cuda", marks=pytest.mark.cuda),
        pytest.param(
            "cuda",
            True,
            "auto",
            False,
            id="cuda-decomposed",
            marks=pytest.mark.cuda,
        ),
        pytest.param("hip", False, "auto", False, id="hip", marks=pytest.mark.rocm),
        pytest.param(
            "hip",
            True,
            "auto",
            False,
            id="hip-decomposed",
            marks=pytest.mark.rocm,
        ),
        pytest.param(
            "hip",
            False,
            "aiter",
            False,
            id="hip-aiter",
            marks=pytest.mark.rocm,
        ),
        pytest.param(
            "hip",
            True,
            "aiter",
            False,
            id="hip-aiter-decomposed",
            marks=pytest.mark.rocm,
        ),
        pytest.param(
            "hip",
            True,
            "aiter",
            True,
            id="hip-aiter-decomposed-decode-graph",
            marks=pytest.mark.rocm,
        ),
    ],
)
def test_qwen38_fp8_gpu_matches_uncompiled(
    request,
    monkeypatch,
    tmp_path,
    mode,
    decompose,
    fp8_gemm_backend,
    decode_graph,
    vllm_device,
):
    """Check FP8 generation with native custom ops and their IREE decompositions."""
    if (mode == "cuda" and not torch.version.cuda) or (
        mode == "hip" and not torch.version.hip
    ):
        pytest.skip(
            f"direct {mode.upper()} execution requires a matching PyTorch build"
        )
    gpu_test_utils.require_gpu(
        vllm_device,
        min_free_bytes=_MIN_GPU_BYTES,
        min_cuda_major=8 if torch.version.cuda else 0,
    )
    if torch.version.hip:
        from vllm.platforms import current_platform

        if not current_platform.supports_fp8():
            pytest.skip("selected ROCm device does not support FP8")
    if fp8_gemm_backend == "aiter":
        arch = torch.cuda.get_device_properties(vllm_device).gcnArchName.split(":")[0]
        if arch != "gfx942":
            pytest.skip("native AITER FNUZ CK coverage requires gfx942")
        if run_aiter_test_in_subprocess(monkeypatch, request.node.nodeid):
            return

    import backend_spy
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    model_dir = request.getfixturevalue("qwen38_model_dir")
    executions = []
    if mode != "fx":
        from kashi.iree_backend import compile_iree_fx

        # Reports are persistent cwd artifacts, unlike the compilation workspace.
        monkeypatch.chdir(tmp_path)
        if decompose:
            monkeypatch.setenv("KASHI_OPTIMIZATION_REPORT", "1")
        monkeypatch.setenv("KASHI_IREE_EXECUTION", mode)
        if mode == "hip":
            from kashi import iree_hip as launcher

            launch_api = "hipModuleLaunchKernel"
        else:
            from kashi import iree_cuda as launcher

            launch_api = "cuLaunchKernel"
        check = launcher._check

        def record_launch(lib, name, status):
            """Count only successful direct launches, not context or device queries."""
            check(lib, name, status)
            if name == launch_api:
                executions.append(name)

        monkeypatch.setattr(launcher, "_check", record_launch)

        def compile_iree(gm, inputs):
            _assert_live_silu_calls(gm)
            weight_shapes = set()
            if fp8_gemm_backend == "aiter":
                native_calls = _native_aiter_calls(gm)
                for node in native_calls:
                    weight = node.args[1].meta.get(
                        "val", node.args[1].meta.get("example_value")
                    )
                    assert isinstance(weight, torch.Tensor)
                    assert weight.dtype == torch.float8_e4m3fnuz
                    weight_shapes.add(tuple(weight.shape))
            result = compile_iree_fx(
                gm, output_dir=tmp_path, decompose_custom_ops=decompose
            )
            assert result.execution_mode == mode
            assert result.hsaco_files if mode == "hip" else result.ptx_files
            assert result.kernel_manifest.is_file()
            assert not (result.artifact_dir / "module.vmfb").exists()
            _assert_silu_decomposition(result, decompose=decompose)
            if fp8_gemm_backend == "aiter":
                assert len(_native_aiter_calls(result.graph)) == len(native_calls)
                if decompose:
                    _assert_fused_residual_rms_norm(result)
            if decompose:
                _assert_qk_fusions(result, gm, tmp_path)

            def run(*args):
                before = len(executions)
                if fp8_gemm_backend == "aiter":
                    with torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU],
                        record_shapes=True,
                    ) as profile:
                        outputs = result.graph(*args)
                    events = profile.events()
                    assert sum(
                        event.name == "vllm::rocm_aiter_gemm_a8w8_blockscale"
                        for event in events
                    ) >= len(native_calls), "native AITER ops did not actually execute"
                    assert_no_weight_sized_copies(events, weight_shapes)
                else:
                    outputs = result.graph(*args)
                assert len(executions) > before
                return outputs

            return run

        monkeypatch.setattr(backend_spy, "compile_fx", compile_iree)

    # cuBLAS settings are proxied by PyTorch, not stored as attributes that
    # pytest can delete on teardown. A bool assignment also enables split-K.
    matmul = torch.backends.cuda.matmul
    previous = (
        matmul.allow_bf16_reduced_precision_reduction,
        matmul.allow_bf16_reduced_precision_reduction_split_k,
    )
    matmul.allow_bf16_reduced_precision_reduction = True
    rtol = 1e-4 if mode == "fx" else 2e-2
    # Distinct FP8 GEMMs add native numerical differences to the compiler budget.
    if fp8_gemm_backend == "aiter":
        rtol = 3e-2
    try:
        _compare(
            model_dir,
            CompilationConfig(
                mode=CompilationMode.DYNAMO_TRACE_ONCE,
                backend=VLLM_BACKEND,
                cudagraph_mode=(
                    CUDAGraphMode.FULL_DECODE_ONLY
                    if decode_graph
                    else CUDAGraphMode.NONE
                ),
                **({"cudagraph_capture_sizes": [1, 2]} if decode_graph else {}),
            ),
            expect_fp8=True,
            gpu_device=vllm_device,
            unfused_fp8_activation=mode != "fx",
            unfused_qk_norm_rope=decompose,
            fp8_gemm_backend=fp8_gemm_backend,
            decode_graph=decode_graph,
            # FP8 can amplify BF16 rounding across layers in IREE comparisons.
            rtol=rtol,
            atol=2e-2 if mode != "fx" else 1e-5,
        )
    finally:
        matmul.allow_bf16_reduced_precision_reduction = previous


def _require_qwen38_cpu_memory():
    """Skip the two-layer model if the host or an ancestor cgroup cannot fit it."""
    import psutil

    available = psutil.virtual_memory().available
    root = Path("/sys/fs/cgroup")
    membership = Path("/proc/self/cgroup")
    group = root
    if membership.is_file():
        for line in membership.read_text().splitlines():
            if line.startswith("0::"):
                group = root / line[3:].lstrip("/")
                break
    # A cgroup can have ample space while an ancestor limits the whole job.
    # Check every level, including the root, against that level's own usage.
    while True:
        limit = group / "memory.max"
        usage = group / "memory.current"
        if limit.is_file() and usage.is_file():
            raw = limit.read_text().strip()
            if raw != "max":
                available = min(available, int(raw) - int(usage.read_text()))
        if group == root:
            break
        group = group.parent
    if available < _MIN_CPU_BYTES:
        pytest.skip(
            "two-layer Qwen3.8 BF16 requires at least 10 GiB of available CPU memory"
        )


@pytest.mark.parametrize("qwen38_model_dir", ["bf16", "fp8"], indirect=True)
@pytest.mark.skipif(
    bool(torch.version.cuda or torch.version.hip), reason="CPU vLLM wheel required"
)
def test_qwen38_cpu_matches_uncompiled(qwen38_model_dir, request):
    """Run BF16 and, on supported CPUs, FP8 two-layer model parity."""
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    variant = request.node.callspec.params["qwen38_model_dir"]
    if variant == "fp8":
        from vllm import _custom_ops as ops

        has_amx = getattr(torch.cpu, "_is_amx_tile_supported", lambda: False)()
        if not has_amx or not getattr(ops, "_supports_cpu_fp8_w8a16", False):
            pytest.skip(
                "vLLM block-FP8 CPU kernels require AMX and the compiled FP8 op"
            )

    _require_qwen38_cpu_memory()
    _compare(
        qwen38_model_dir,
        CompilationConfig(
            mode=CompilationMode.DYNAMO_TRACE_ONCE,
            backend=VLLM_BACKEND,
            cudagraph_mode=CUDAGraphMode.NONE,
        ),
        expect_fp8=variant == "fp8",
    )


@pytest.mark.parametrize("qwen38_model_dir", ["bf16"], indirect=True)
@pytest.mark.skipif(
    bool(torch.version.cuda or torch.version.hip), reason="CPU vLLM wheel required"
)
def test_qwen38_iree_cpu_matches_uncompiled(qwen38_model_dir, monkeypatch, tmp_path):
    """Run BF16 Qwen3.8 generation with direct LLVM CPU workgroups."""
    import backend_spy
    from kashi import iree_cpu
    from kashi.iree_backend import compile_iree_fx
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    _require_qwen38_cpu_memory()
    monkeypatch.setenv("KASHI_IREE_EXECUTION", "native")
    launch = iree_cpu._launch_cpu
    executions = 0

    def record_launch(*args):
        """Count actual native CPU dispatches during each graph invocation."""
        nonlocal executions
        launch(*args)
        executions += 1

    def compile_iree(gm, _inputs):
        compilation = compile_iree_fx(gm, output_dir=tmp_path)
        assert compilation.execution_mode == "native"
        assert compilation.kernel_manifest.is_file()
        assert not (compilation.artifact_dir / "module.vmfb").exists()

        def run(*args):
            # Require a compiled CPU call during generation, not just warmup.
            before = executions
            result = compilation.graph(*args)
            assert executions > before
            return result

        return run

    monkeypatch.setattr(iree_cpu, "_launch_cpu", record_launch)
    monkeypatch.setattr(backend_spy, "compile_fx", compile_iree)
    _compare(
        qwen38_model_dir,
        CompilationConfig(
            mode=CompilationMode.DYNAMO_TRACE_ONCE,
            backend=VLLM_BACKEND,
            cudagraph_mode=CUDAGraphMode.NONE,
        ),
        expect_fp8=False,
        rtol=2e-2,
        atol=2e-2,
    )
