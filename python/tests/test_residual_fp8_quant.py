"""Exercise Qwen's residual-add and group FP8 quantization on ROCm."""

import json

import pytest
import torch
from kashi.iree_backend import compile_iree_fx
from kashi.iree_reassembly import IreeKernel


@pytest.mark.rocm
@pytest.mark.skipif(not torch.version.hip, reason="requires ROCm")
@pytest.mark.parametrize(
    "case",
    [
        "fuse",
        "padded-zero",
        "single-group",
        "transposed",
        "shared-norm",
        "strided",
        "broadcast",
        "decompose-off",
    ],
)
def test_qwen_residual_norm_group_quant(tmp_path, monkeypatch, case):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KASHI_OPTIMIZATION_REPORT", "1")
    import vllm._aiter_ops  # noqa: F401 - registers the real quantization ops

    quant = torch.ops.vllm.rocm_aiter_group_fp8_quant.default
    fused = case in ("fuse", "padded-zero", "single-group")

    class Epilogue(torch.nn.Module):
        def forward(self, x, residual, weight):
            summed = x.float() + residual.float()
            rounded = summed.to(x.dtype)
            epsilon = 6.625 if case == "padded-zero" else 1e-6
            inv_rms = torch.rsqrt(summed.pow(2).mean(-1, keepdim=True) + epsilon)
            norm = ((summed * inv_rms).float() * (weight.float() + 1.0)).to(x.dtype)
            values, scales = quant(
                norm.view(-1, x.shape[-1]), 128, case == "transposed"
            )
            return values, scales, rounded, norm if case == "shared-norm" else None

    rng = torch.Generator(device="cuda").manual_seed(7)
    width = 128 if case == "single-group" else 5120
    x, residual = (
        torch.randn((2, width), device="cuda", generator=rng).bfloat16()
        for _ in range(2)
    )
    if case == "strided":
        x = x.T.contiguous().T
    if case == "broadcast":
        residual = residual[:1]
    weight = torch.randn(width, device="cuda", generator=rng).bfloat16() / 4
    if case == "padded-zero":
        summed = torch.tensor(
            [[3, -1.5, 6, -3, 0, 0], [6, 3, 0, 0, -3, 1.5]],
            dtype=torch.bfloat16,
            device="cuda",
        ).repeat_interleave(64, dim=-1)
        x, residual = summed / 4, summed * 0.75
        weight = torch.tensor(
            [0.25, -0.5, 0.125], dtype=x.dtype, device=x.device
        ).repeat_interleave(128)
    args = (x, residual, weight)

    def backend(original, _inputs):
        compiled = compile_iree_fx(
            original,
            output_dir=tmp_path,
            rocm_target="gfx942",
            decompose_custom_ops=case != "decompose-off",
        )
        name = "kashi-fuse-residual-fp8-quant"
        count = int(fused)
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
        assert bool(graph.find_nodes(op="call_function", target=quant)) == (not fused)
        if fused:
            (kernel,) = [
                node for node in graph.nodes if isinstance(node.target, IreeKernel)
            ]
            assert kernel.kwargs["result_dtypes"] == [
                torch.float8_e4m3fnuz,
                torch.float32,
                torch.bfloat16,
            ]
        return compiled.graph

    original = Epilogue()
    compiled = torch.compile(original, backend=backend, fullgraph=True, dynamic=False)
    values, scales, result_residual, norm = compiled(*args)
    if case == "padded-zero":
        expected_values = torch.tensor(
            [[240, -120, 240, -120, 0, 0], [240, 120, 0, 0, -240, 120]],
            dtype=torch.float32,
            device=x.device,
        ).repeat_interleave(64, dim=-1)
        expected_scales = (
            torch.tensor(
                [[0.9375, 0.75, 1e-10], [1.875, 1e-10, 0.84375]], device=x.device
            )
            / 240
        )
        assert values.shape == x.shape and values.dtype == torch.float8_e4m3fnuz
        assert scales.stride() == (3, 1)
        torch.testing.assert_close(values.float(), expected_values, rtol=0, atol=0)
        torch.testing.assert_close(scales, expected_scales, rtol=1e-6, atol=0)
        torch.testing.assert_close(result_residual, summed, rtol=0, atol=0)
        return
    ref_values, ref_scales, ref_residual, ref_norm = original(*args)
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
