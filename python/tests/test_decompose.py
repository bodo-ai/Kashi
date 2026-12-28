"""Opt-in decomposition of vLLM custom operators into ATen operators.

Graphs are plain Python functions traced with ``make_fx`` on fake tensors.
"""

import os

import pytest
import torch
import vllm._custom_ops  # registers torch.ops._C
import vllm.model_executor.layers.rotary_embedding.mrope  # noqa: F401
from gpu_test_utils import (
    cuda_codegen_only,
    cuda_gpu_required,
    skip_cuda_on_rocm,
    skip_iree_gpu_on_macos,
)
from kashi.decompose import DECOMPOSED_FROM_KEY, decompose_custom_ops
from kashi.importer import _normalize, import_fx
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

C = torch.ops._C
EPS = 1e-6
T, HEAD = 5, 16


def _trace(program, *inputs):
    """Trace ``program`` into an ATen graph with FakeTensor ``val`` metadata."""
    # The varargs wrapper stops make_fx from counting keyword-only parameters.
    return make_fx(lambda *args: program(*args), tracing_mode="fake")(*inputs)


def _custom_ops(gm):
    return [
        n
        for n in gm.graph.nodes
        if isinstance(n.target, torch._ops.OpOverload) and n.target.namespace != "aten"
    ]


def _decompose(program, *inputs):
    """Trace, functionalize and decompose ``program``; a leftover custom op would
    run on CPU."""
    gm = _normalize(_trace(program, *inputs), decompose_custom_ops=True)
    assert not _custom_ops(gm)
    return gm


# --- Programs shared by the CPU, wiring and CUDA parity tests. ---------------


def _rms_norm(x, w):
    out = torch.empty_like(x)
    C.rms_norm(out, x, w, EPS)
    return out


def _fused_add_rms_norm(x, res, w):
    x, res = x.clone(), res.clone()
    C.fused_add_rms_norm(x, res, w, EPS)
    return x, res


def _silu_and_mul(x):
    out = x.new_empty(x.shape[0], x.shape[1] // 2)
    C.silu_and_mul(out, x)
    return out


def _rope(
    pos, q, k, cache, *, key=True, is_neox=True, rope_dim_offset=0, inverse=False
):
    q, k = q.clone(), (k.clone() if key else None)
    C.rotary_embedding(pos, q, k, HEAD, cache, is_neox, rope_dim_offset, inverse)
    return (q, k) if key else q


def _two_norms_then_silu(x, w):
    return _silu_and_mul(_rms_norm(_rms_norm(x, w), w))


def _rope_inputs(cache_width=HEAD):
    positions = torch.tensor([0, 3, 1, 9, 4])
    return (
        positions,
        torch.randn(T, 2 * HEAD),
        torch.randn(T, HEAD),
        torch.randn(10, cache_width),
    )


# --- Independent references (vLLM's CUDA kernels cannot run on CPU). ---------


def _ref_rms(x, w):
    x32 = x.float()
    out = (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype)
    return out if w is None else out * w


def _ref_silu_and_mul(x):
    half = x.shape[-1] // 2
    return torch.nn.functional.silu(x[:, :half]) * x[:, half:]


def _ref_rope(positions, x, cache):
    width = cache.shape[-1]
    cos, sin = (part.unsqueeze(-2) for part in cache[positions].chunk(2, -1))
    heads = x.view(x.shape[0], -1, HEAD)
    x1, x2 = heads[..., :width].chunk(2, -1)
    return torch.cat(
        (x1 * cos - x2 * sin, x2 * cos + x1 * sin, heads[..., width:]), -1
    ).view(x.shape)


# --- Numerics of each rule. ---------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_weight", [True, False])
def test_rms_norm(dtype, with_weight):
    """Later reads see the normalized values in the input dtype, weight optional."""
    x, w = torch.randn(3, 8, dtype=dtype), torch.randn(8, dtype=dtype)
    gm = _decompose(lambda x, w: _rms_norm(x, w if with_weight else None), x, w)

    result = gm(x, w)
    assert result.dtype == dtype
    tol = {"rtol": 2e-2, "atol": 2e-2} if dtype == torch.bfloat16 else {}
    torch.testing.assert_close(result, _ref_rms(x, w if with_weight else None), **tol)


def test_fused_add_rms_norm_updates_both_buffers_in_order():
    """Both buffers are updated for later reads; earlier reads keep old values."""

    def program(x, y, res, w):
        i, r = x.clone(), res.clone()
        before = i * 2
        C.fused_add_rms_norm(i, r, w, EPS)
        i2 = y + i
        C.fused_add_rms_norm(i2, r, w, EPS)
        return before, i2, r

    inputs = x, y, res, w = (
        torch.randn(3, 8),
        torch.randn(3, 8),
        torch.randn(3, 8),
        torch.randn(8),
    )
    before, i2, r = _decompose(program, *inputs)(*inputs)

    r1 = x + res
    r2 = y + _ref_rms(r1, w) + r1
    torch.testing.assert_close(before, 2 * x)
    torch.testing.assert_close(r, r2)
    torch.testing.assert_close(i2, _ref_rms(r2, w))


def test_silu_and_mul():
    """Output is silu(first half) * second half."""
    x = torch.randn(3, 8)
    torch.testing.assert_close(_decompose(_silu_and_mul, x)(x), _ref_silu_and_mul(x))


@pytest.mark.parametrize("width", [HEAD, HEAD // 2], ids=["full-head", "partial-head"])
def test_rotary_embedding_neox(width):
    """Rotate only the cache-defined prefix of each query and key head."""
    inputs = pos, q, k, cache = _rope_inputs(width)
    q_out, k_out = _decompose(_rope, *inputs)(*inputs)

    torch.testing.assert_close(q_out, _ref_rope(pos, q, cache))
    torch.testing.assert_close(k_out, _ref_rope(pos, k, cache))


@pytest.mark.parametrize("donate", [False, True], ids=["functional", "donated"])
def test_vllm_rope_and_rms_norm_keep_native_precision(donate):
    """Round to BF16 at the native gain/factor boundaries, not only at output.

    RMS normalization divides by each vector's root-mean-square magnitude;
    its learned per-channel gain multiplies an already-rounded BF16 value.
    Rotary position encoding likewise rounds the FP32 cosine/sine cache to
    BF16 before multiplying. Moving either cast would change these exact
    results. The donated variant may reuse the normalized Q/K buffers.
    """
    from vllm import ir

    def program(q, k, weight, positions, cache):
        q = ir.ops.rms_norm(q, weight, EPS)
        k = ir.ops.rms_norm(k, weight, EPS)
        rotary = ir.ops.rotary_embedding
        if donate:
            rotary = rotary.maybe_inplace
        q, k = rotary(positions, q, k, HEAD, cache, True)
        return q, k

    rng = torch.Generator().manual_seed(7)
    q = torch.randn(T, 2, HEAD, generator=rng, dtype=torch.bfloat16)
    k = torch.randn(T, 1, HEAD, generator=rng, dtype=torch.bfloat16)
    weight = torch.randn(HEAD, generator=rng, dtype=torch.bfloat16)
    cache = torch.randn(10, HEAD // 2, generator=rng)
    # Native RoPE truncates a 1D positions buffer to the actual query length;
    # the unused 99 is outside the ten-row cache and must never be looked up.
    positions = torch.tensor([0, 3, 1, 9, 4, 99])
    args = q, k, weight, positions, cache
    q, k = (
        _ref_rope(positions[:T], _ref_rms(x, weight), cache.bfloat16()) for x in (q, k)
    )
    torch.testing.assert_close(
        _decompose(program, *args)(*args), (q, k), atol=0, rtol=0
    )


def test_vllm_rope_with_batched_positions():
    """Use one cache row per sequence token, not per outer batch item."""
    from vllm import ir

    def program(positions, q, k, cache):
        q_out, k_out = ir.ops.rotary_embedding(positions, q, k, HEAD, cache, True)
        return q_out, k_out

    rng = torch.Generator().manual_seed(7)
    positions = torch.tensor([[2, 0, 3], [4, 1, 0]])
    q = torch.randn(2, 3, 2 * HEAD, generator=rng)
    k = torch.randn(2, 3, HEAD, generator=rng)
    cache = torch.randn(5, HEAD, generator=rng)
    expected = tuple(
        _ref_rope(positions.flatten(), x.flatten(0, 1), cache).view_as(x)
        for x in (q, k)
    )
    actual = _decompose(program, positions, q, k, cache)(positions, q, k, cache)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_vllm_rope_rejects_donated_graph_inputs():
    """Dropping the write would change what callers see in their input tensors."""
    from vllm import ir

    def program(q, k, positions, cache):
        q_out, k_out = ir.ops.rotary_embedding.maybe_inplace(
            positions, q, k, HEAD, cache, True
        )
        return q_out, k_out

    positions, q, k, cache = _rope_inputs()
    with pytest.raises(NotImplementedError, match="mutates a graph input"):
        _normalize(_trace(program, q, k, positions, cache), decompose_custom_ops=True)


@pytest.mark.parametrize("is_neox", [True, False], ids=["neox", "gptj"])
@pytest.mark.parametrize(
    "interleaved, axes",
    [(True, [0, 1, 2, 0]), (False, [0, 0, 1, 2])],
    ids=["interleaved", "sectioned"],
)
@pytest.mark.parametrize("head_size", [8, 11], ids=["full-head", "partial-head"])
def test_mrope_rotates_heads_with_distinct_axis_positions(
    is_neox, interleaved, axes, head_size
):
    """Use each pair's selected position axis and preserve unrotated components.

    Each input row is one token; query has two independent vector groups
    (heads), while key has one. The three position rows deliberately disagree,
    so choosing the wrong time/height/width coordinate changes the answer.
    NeoX pairs opposite halves of the rotated prefix; GPT-J pairs neighbors.
    The odd partial-head case also detects invalid reads past the rotated part.
    """
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    rotary_dim = 8

    def program(positions, q, k, cache):
        q, k = q * 2, k * 2
        before = q + 1
        torch.ops.vllm.mrope(
            positions, q, k, cache, head_size, rotary_dim, 2, 1, 1, interleaved, is_neox
        )
        return before, q, k

    rng = torch.Generator().manual_seed(7)
    positions = torch.tensor([[0, 3, 1], [1, 5, 6], [4, 7, 2]])
    q = torch.randn(3, 2 * head_size, generator=rng, dtype=torch.bfloat16)
    k = torch.randn(3, head_size, generator=rng, dtype=torch.bfloat16)
    cache = torch.randn(8, rotary_dim, generator=rng, dtype=torch.bfloat16)
    if head_size > rotary_dim:
        q[0, rotary_dim] = -0.0
        k[1, -1] = torch.nan
    gm = _decompose(program, positions[:, :2], q[:2], k[:2], cache)

    # Execute three tokens after tracing two, so no reshape can accidentally
    # bake in the trace's token count. Distinct axes and per-pair factors also
    # detect choosing the right position coordinate for the wrong channel pair.
    before, actual_q, actual_k = gm(positions, q, k, cache)
    freq = torch.arange(rotary_dim // 2)
    rows = positions[axes].T
    cos = cache[rows, freq]
    sin = cache[rows, freq + rotary_dim // 2]
    torch.testing.assert_close(before, q * 2 + 1, atol=0, rtol=0)
    for actual, source in ((actual_q, q), (actual_k, k)):
        heads = (source * 2).view(3, -1, head_size)
        got = actual.view_as(heads)
        expected = ApplyRotaryEmb.forward_static(
            heads[..., :rotary_dim], cos, sin, is_neox
        )
        torch.testing.assert_close(got[..., :rotary_dim], expected, atol=0, rtol=0)
        # Compare bits so even the sign of a tail zero and a NaN are preserved.
        assert torch.equal(
            got[..., rotary_dim:].view(torch.int16),
            heads[..., rotary_dim:].view(torch.int16),
        )


def test_rotary_views_keep_token_dim_symbolic():
    """Reshapes use -1 for tokens so the traced token count isn't baked in."""
    gm = _decompose(_rope, *_rope_inputs())

    views = [n for n in gm.graph.nodes if n.target is torch.ops.aten.view.default]
    assert views and all(n.args[1][0] == -1 for n in views)


def test_rms_norm_then_rotary_through_views():
    """Qwen3 q-norm: mutations through views reach reads through later views."""

    def program(pos, q, k, cache, w):
        per_head = q.view(-1, 2, HEAD)
        normed = torch.empty_like(per_head)
        C.rms_norm(normed, per_head, w, EPS)
        flat = normed.view(-1, 2 * HEAD)
        C.rotary_embedding(pos, flat, k.clone(), HEAD, cache, True)
        return flat.view(-1, 2, HEAD)

    inputs = pos, q, _, cache, w = (*_rope_inputs(), torch.randn(HEAD))
    result = _decompose(program, *inputs)(*inputs)

    normed = _ref_rms(q.view(T, 2, HEAD), w).view(T, 2 * HEAD)
    torch.testing.assert_close(result, _ref_rope(pos, normed, cache).view(T, 2, HEAD))


@pytest.mark.parametrize(
    "variant, cache_width",
    [
        ({"is_neox": False}, HEAD),
        ({"rope_dim_offset": 1}, HEAD),
        ({"inverse": True}, HEAD),
        ({"key": False}, HEAD),
    ],
    ids=["not_neox", "rope_dim_offset", "inverse", "no_key"],
)
def test_unsupported_rotary_variants_raise(variant, cache_width):
    """Reject non-NeoX, offset, inverse and query-only legacy calls."""
    gm = _trace(lambda *args: _rope(*args, **variant), *_rope_inputs(cache_width))

    with pytest.raises(NotImplementedError, match="rotary_embedding"):
        decompose_custom_ops(gm.graph)


# --- Writes the rewrite cannot express. --------------------------------------


def _writes_graph_input(out, x):
    C.rms_norm(out, x, None, EPS)
    return out


def _writes_slice_of_graph_input(buf, x):
    C.rms_norm(buf[:3], x, None, EPS)
    return buf


def _reads_view_base_after_write(x):
    base = torch.empty_like(x).unsqueeze(0)
    C.rms_norm(base.squeeze(0), x, None, EPS)
    return -base


def _reads_split_base_after_write(x, w):
    qkv = x.clone()
    q, _ = qkv.split([8, 8], -1)
    C.rms_norm(q, q, w, EPS)
    return -qkv


@pytest.mark.parametrize(
    "program, inputs, match",
    [
        (_writes_graph_input, (torch.empty(3, 8), torch.randn(3, 8)), "graph input"),
        (
            _writes_slice_of_graph_input,
            (torch.empty(5, 8), torch.randn(3, 8)),
            "graph input",
        ),
        (_reads_view_base_after_write, (torch.randn(3, 8),), "alias"),
        (_reads_split_base_after_write, (torch.randn(3, 16), torch.randn(8)), "alias"),
    ],
    ids=["graph_input", "slice_of_graph_input", "view_base", "split_base"],
)
def test_unrepresentable_writes_raise(program, inputs, match):
    """Writes visible to the caller or through another alias raise."""
    gm = _trace(program, *inputs)

    with pytest.raises(NotImplementedError, match=match):
        decompose_custom_ops(gm.graph)


# --- Tagging and graph hygiene. -----------------------------------------------


def test_each_call_gets_its_own_tag():
    """Each call's nodes get a unique ``<op>#<n>`` tag; existing nodes don't."""
    gm = _trace(_two_norms_then_silu, torch.randn(3, 8), torch.randn(8))
    existing = {n.name for n in gm.graph.nodes}
    gm = _normalize(gm, decompose_custom_ops=True)

    tags = {n.meta.get(DECOMPOSED_FROM_KEY) for n in gm.graph.nodes} - {None}
    assert tags == {"_C.rms_norm#0", "_C.rms_norm#1", "_C.silu_and_mul#0"}
    assert all(
        DECOMPOSED_FROM_KEY not in n.meta for n in gm.graph.nodes if n.name in existing
    )


def test_uses_the_graph_fake_mode_inside_a_dynamo_backend():
    """Uses the graph's fake mode, not the Dynamo TracingContext's."""
    from torch._guards import TracingContext, tracing

    gm = _trace(_rms_norm, torch.randn(3, 8), torch.randn(8))

    with tracing(TracingContext(FakeTensorMode())):
        decompose_custom_ops(gm.graph)

    assert not _custom_ops(gm)


def test_graph_without_custom_ops_is_unchanged():
    """Graphs without custom ops are left untouched."""
    gm = _trace(torch.neg, torch.randn(3))
    before = str(gm.graph)

    decompose_custom_ops(gm.graph)

    assert str(gm.graph) == before


# --- Wiring: import_fx, MLIR locations, partitioning and compile_iree_fx. ----


def _import(decompose):
    gm = _trace(_two_norms_then_silu, torch.randn(3, 8), torch.randn(8))
    return import_fx(gm, decompose_custom_ops=decompose).module


def test_import_turns_tags_into_name_locations():
    """import_fx decomposes all custom ops and turns tags into NameLocs."""
    module = _import(decompose=True)

    assert module.operation.verify()
    asm = module.operation.get_asm(enable_debug_info=True)
    assert "torch.operator" not in asm
    for tag in ("_C.rms_norm#0", "_C.rms_norm#1", "_C.silu_and_mul#0"):
        assert f'"kashi.decomposed:{tag}"' in asm


def test_import_without_flag_keeps_custom_ops():
    """Decomposition is opt-in."""
    asm = _import(decompose=False).operation.get_asm(enable_debug_info=True)

    assert 'torch.operator "torch._C.rms_norm"' in asm
    assert 'torch.operator "torch.kashi.silu_and_mul"' in asm
    assert "kashi.decomposed" not in asm


@pytest.mark.parametrize(
    "target",
    [
        pytest.param(None, id="cpu"),
        pytest.param(
            "sm_80",
            id="cuda",
            marks=[
                pytest.mark.cuda,
                pytest.mark.cuda_codegen_only,
                skip_cuda_on_rocm,
                skip_iree_gpu_on_macos,
            ],
        ),
        pytest.param(
            "gfx942",
            id="rocm",
            marks=pytest.mark.skipif(
                not torch.version.hip
                and os.environ.get("KASHI_TEST_ROCM_COMPILER") != "1",
                reason="ROCm-enabled embedded compiler required",
            ),
        ),
    ],
)
@pytest.mark.parametrize("decompose", [True, False], ids=["custom-op", "aten"])
def test_packed_silu_and_mul_uses_one_dispatch(tmp_path, target, decompose):
    from kashi.iree_backend import compile_iree_fx
    from kashi.iree_reassembly import IreeKernel

    half = 17408  # Qwen's gate/up projection width per half.
    width = 2 * half

    class Epilogue(torch.nn.Module):
        def forward(self, packed):
            if decompose:
                return _silu_and_mul(packed)
            return torch.nn.functional.silu(packed[..., :half]) * packed[..., half:]

    example = torch.empty(2, width, dtype=torch.bfloat16)
    graph = torch.export.export(
        Epilogue(), (example,), dynamic_shapes=({0: torch.export.Dim("tokens")},)
    ).graph_module
    compiled = compile_iree_fx(
        graph,
        output_dir=tmp_path,
        cuda_target=target if target == "sm_80" else None,
        rocm_target=target if target == "gfx942" else None,
        decompose_custom_ops=decompose,
    )
    # Strided half-row views would be materialized before dense dispatch binding.
    driver = (compiled.artifact_dir / "driver.mlir").read_text()
    assert "torch.aten.slice.Tensor" not in driver
    launches = [
        n for n in compiled.graph.graph.nodes if isinstance(n.target, IreeKernel)
    ]
    assert len(launches) == 1
    assert not any(
        n.target == torch.ops.aten.contiguous.default
        and isinstance(n.args[0], torch.fx.Node)
        and n.args[0].op != "placeholder"
        for n in compiled.graph.graph.nodes
    )
    if target is None:
        for tokens in (1, 2, 5):
            packed = (
                torch.linspace(-2, 2, tokens * width).view(tokens, width).bfloat16()
            )
            torch.testing.assert_close(
                compiled.graph(packed)[0],
                _ref_silu_and_mul(packed),
                rtol=2e-2,
                atol=2e-2,
            )


@cuda_codegen_only
def test_partitioned_artifact_keeps_tags(tmp_path):
    """Tags survive the IREE pipeline into ``partitioned.mlir``."""
    from kashi.iree_backend import compile_iree_fx

    gm = _trace(_two_norms_then_silu, torch.randn(3, 8), torch.randn(8))
    result = compile_iree_fx(
        gm, output_dir=tmp_path, cuda_target="sm_80", decompose_custom_ops=True
    )

    partitioned = (result.artifact_dir / "partitioned.mlir").read_text()
    assert "kashi.decomposed:_C.rms_norm#0" in partitioned


def _mrope(positions, q, k, cache):
    """Rotate only half of each head, with different axes sharing the cache."""
    q, k = q.clone(), k.clone()
    torch.ops.vllm.mrope(positions, q, k, cache, HEAD, 8, 2, 1, 1, True, True)
    return q, k


def _ref_mrope(positions, q, k, cache):
    """Independent partial-head NeoX reference for sections [2, 1, 1]."""
    # Four frequency pairs use time, height, width, time respectively. Query
    # and key share these factors even though their numbers of heads differ.
    rows = positions[[0, 1, 2, 0]].T
    columns = torch.arange(4, device=positions.device)
    cos = cache[rows, columns].unsqueeze(-2)
    sin = cache[rows, columns + 4].unsqueeze(-2)
    outputs = []
    for value in (q, k):
        heads = value.view(value.shape[0], -1, HEAD)
        first, second = heads[..., :8].chunk(2, -1)
        rotated = torch.cat(
            (first * cos - second * sin, second * cos + first * sin, heads[..., 8:]),
            -1,
        )
        outputs.append(rotated.view_as(value))
    return tuple(outputs)


@pytest.mark.parametrize(
    "backend",
    [
        "native",
        pytest.param("cuda", marks=pytest.mark.cuda),
        pytest.param("hip", marks=pytest.mark.rocm),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "program",
    [_rms_norm, _fused_add_rms_norm, _silu_and_mul, _rope, _mrope],
    ids=["rms_norm", "fused_add_rms_norm", "silu_and_mul", "rotary", "mrope"],
)
def test_iree_decomposition_executes_like_reference(tmp_path, backend, dtype, program):
    """Catch lowering, partition/reassembly and numerical faults, not just FX math.

    GPU cases also compare with vLLM's original kernels. CPU cases use the
    independent formulas because vLLM's custom kernels cannot execute there.
    Both batch sizes compile independently: decode's size-one dimensions can
    take different layout and broadcast paths from a multi-token prefill.
    """
    from kashi.iree_backend import compile_iree_fx
    from kashi.iree_reassembly import IreeKernel

    if backend != "native":
        matching_build = torch.version.hip if backend == "hip" else torch.version.cuda
        if not matching_build or not torch.cuda.is_available():
            pytest.skip(f"{backend} PyTorch and a GPU required")
    device = "cpu" if backend == "native" else "cuda"
    # BF16 kernels can differ by rounding at fused intermediate operations;
    # retain tight FP32 checks and bound BF16 error without changing the model
    # integration tests' existing generation-parity tolerances.
    tolerance = (
        {"rtol": 2e-2, "atol": 2e-2}
        if dtype == torch.bfloat16
        else {"rtol": 1e-4, "atol": 1e-5}
    )
    for tokens in (5, 1):
        x = torch.linspace(-2, 2, tokens * 2 * HEAD, dtype=dtype, device=device).view(
            tokens, 2 * HEAD
        )
        weight = torch.linspace(0.5, 1.5, 2 * HEAD, dtype=dtype, device=device)
        if program is _rms_norm:
            inputs = (x, weight)
            expected = _ref_rms(*inputs)
        elif program is _fused_add_rms_norm:
            residual = x.flip(-1) * 0.25
            inputs = (x, residual, weight)
            summed = x + residual
            expected = (_ref_rms(summed, weight), summed)
        elif program is _silu_and_mul:
            inputs = (x,)
            expected = _ref_silu_and_mul(x)
        else:
            positions = torch.tensor([0, 3, 1, 9, 4], device=device)[:tokens]
            key = x[:, :HEAD].contiguous()
            cache_width = 8 if program is _mrope else HEAD
            cache = torch.linspace(
                -1, 1, 10 * cache_width, dtype=dtype, device=device
            ).view(10, cache_width)
            if program is _mrope:
                positions = torch.stack(
                    (positions, (positions + 1) % 10, (positions + 3) % 10)
                )
                inputs = (positions, x, key, cache)
                expected = _ref_mrope(*inputs)
            else:
                inputs = (positions, x, key, cache)
                expected = (
                    _ref_rope(positions, x, cache),
                    _ref_rope(positions, key, cache),
                )

        compilation = compile_iree_fx(
            _trace(program, *inputs), output_dir=tmp_path, decompose_custom_ops=True
        )
        assert compilation.execution_mode == backend
        assert any(
            isinstance(node.target, IreeKernel)
            for node in compilation.graph.graph.nodes
        )
        actual = compilation.graph(*inputs)
        torch.testing.assert_close(actual, expected, **tolerance)
        if backend != "native":
            torch.testing.assert_close(actual, program(*inputs), **tolerance)


# --- Parity with vLLM's real kernels (CUDA only). -----------------------------


@cuda_gpu_required
@pytest.mark.parametrize(
    "program, inputs",
    [
        (_rms_norm, lambda: (torch.randn(3, 8), torch.randn(8))),
        (
            _fused_add_rms_norm,
            lambda: (torch.randn(3, 8), torch.randn(3, 8), torch.randn(8)),
        ),
        (_silu_and_mul, lambda: (torch.randn(3, 8),)),
        (_rope, _rope_inputs),
    ],
    ids=["rms_norm", "fused_add_rms_norm", "silu_and_mul", "rotary_embedding"],
)
def test_decomposition_matches_vllm_kernel_on_cuda(program, inputs):
    """Decomposition matches vLLM's real kernel."""
    inputs = [t.cuda() for t in inputs()]

    torch.testing.assert_close(
        _decompose(program, *inputs)(*inputs), program(*inputs), rtol=1e-4, atol=1e-4
    )
