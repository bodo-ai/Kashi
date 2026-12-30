"""Exercise Qwen's residual-add and group FP8 quantization on ROCm."""

import json
import operator

import pytest
import torch
from kashi.iree_backend import compile_iree_fx
from torch._subclasses.fake_tensor import FakeTensorMode


def test_residual_fp8_quant_fake_output_contract():
    with FakeTensorMode():
        x = torch.empty((2, 384), dtype=torch.bfloat16)
        weight = torch.empty(384, dtype=x.dtype)
        values, scales, residual = torch.ops.kashi.residual_rms_fp8_quant(
            x, torch.empty_like(x), weight, 1e-6
        )

    assert values.shape == x.shape
    assert values.dtype == torch.float8_e4m3fnuz
    assert scales.shape == (2, 3)
    assert scales.dtype == torch.float32
    assert scales.stride() == (3, 1)
    assert residual.shape == x.shape
    assert residual.dtype == x.dtype


def test_interpreted_residual_fp8_quant_with_padded_and_zero_groups():
    triton = pytest.importorskip("triton")
    if not triton.knobs.runtime.interpret:
        pytest.skip("Triton interpreter required")
    from kashi._residual_fp8_kernel import launch

    summed = torch.tensor(
        [[3, -1.5, 6, -3, 0, 0], [6, 3, 0, 0, -3, 1.5]], dtype=torch.bfloat16
    ).repeat_interleave(64, dim=-1)
    weight = torch.tensor([0.25, -0.5, 0.125], dtype=summed.dtype).repeat_interleave(
        128
    )
    epsilon = 4.0**2 - summed[0].float().square().mean().item()
    values, scales, residual_out = launch(summed / 4, summed * 0.75, weight, epsilon)

    expected_scales = (
        torch.tensor([[0.9375, 0.75, 1e-10], [1.875, 1e-10, 0.84375]]) / 240
    )
    expected_values = torch.tensor(
        [
            [240.0, -120.0, 240.0, -120.0, 0.0, 0.0],
            [240.0, 120.0, 0.0, 0.0, -240.0, 120.0],
        ]
    ).repeat_interleave(64, dim=-1)
    assert values.dtype == torch.float8_e4m3fnuz
    torch.testing.assert_close(values.float(), expected_values, rtol=0, atol=0)
    torch.testing.assert_close(scales, expected_scales, rtol=1e-6, atol=0)
    torch.testing.assert_close(residual_out, summed, rtol=0, atol=0)


@pytest.mark.rocm
@pytest.mark.skipif(not torch.version.hip, reason="requires ROCm")
@pytest.mark.parametrize(
    "case",
    ["fuse", "transposed", "shared-norm", "strided", "broadcast", "decompose-off"],
)
def test_qwen_residual_norm_group_quant(tmp_path, monkeypatch, case):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KASHI_OPTIMIZATION_REPORT", "1")
    import vllm._aiter_ops  # noqa: F401 - registers the real quantization ops

    quant = torch.ops.vllm.rocm_aiter_group_fp8_quant.default
    fused = torch.ops.kashi.residual_rms_fp8_quant.default

    class Epilogue(torch.nn.Module):
        def forward(self, x, residual, weight):
            summed = x.float() + residual.float()
            rounded = summed.to(x.dtype)
            inv_rms = torch.rsqrt(summed.pow(2).mean(-1, keepdim=True) + 1e-6)
            norm = ((summed * inv_rms).float() * (weight.float() + 1.0)).to(x.dtype)
            values, scales = quant(
                norm.view(-1, x.shape[-1]), 128, case == "transposed"
            )
            return values, scales, rounded, norm if case == "shared-norm" else None

    rng = torch.Generator(device="cuda").manual_seed(7)
    width = 5120
    x, residual = (
        torch.randn((2, width), device="cuda", generator=rng).bfloat16()
        for _ in range(2)
    )
    if case == "strided":
        x = x.T.contiguous().T
    if case == "broadcast":
        residual = residual[:1]
    weight = torch.randn(width, device="cuda", generator=rng).bfloat16() / 4
    args = (x, residual, weight)

    def backend(original, _inputs):
        compiled = compile_iree_fx(
            original,
            output_dir=tmp_path,
            rocm_target="gfx942",
            decompose_custom_ops=case != "decompose-off",
        )
        name = "kashi-fuse-residual-fp8-quant"
        count = int(case == "fuse")
        counts = json.loads(
            (compiled.artifact_dir / "optimization-counts.json").read_text()
        )
        assert counts[name] == count
        (report,) = tmp_path.glob("kashi-optimization-report-*.md")
        assert f"| {name} | {count} |" in report.read_text()
        assert (
            "torch.kashi.residual_rms_fp8_quant"
            not in (compiled.artifact_dir / "torch_ir.mlir").read_text()
        ), "the FX importer must not perform the rewrite"
        graph = compiled.graph.graph
        assert bool(graph.find_nodes(op="call_function", target=fused)) == (
            case == "fuse"
        ), graph
        assert bool(graph.find_nodes(op="call_function", target=quant)) == (
            case != "fuse"
        )
        if case == "fuse":
            # No separate weight-preparation or normalization kernel remains.
            assert all(
                node.target in (fused, operator.getitem)
                for node in graph.nodes
                if node.op == "call_function"
            ), graph
        return compiled.graph

    original = Epilogue()
    ref_values, ref_scales, ref_residual, ref_norm = original(*args)
    compiled = torch.compile(original, backend=backend, fullgraph=True)
    values, scales, result_residual, norm = compiled(*args)
    if case == "shared-norm":
        torch.testing.assert_close(norm, ref_norm, rtol=0.01, atol=0.01)
    assert scales.stride() == ref_scales.stride()
    torch.testing.assert_close(result_residual, ref_residual, rtol=0, atol=0)
    # Reduction order can differ, but the fused path must retain the BF16 boundary.
    torch.testing.assert_close(scales, ref_scales, rtol=0.005, atol=0)
    result = values.float() * scales.repeat_interleave(128, dim=-1)
    reference = ref_values.float() * ref_scales.repeat_interleave(128, dim=-1)
    assert (
        result - reference
    ).square().mean().sqrt() / reference.square().mean().sqrt() < 0.035
