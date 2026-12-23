"""Check native FNUZ AITER block-scaled GEMM storage and HIP graph semantics."""

import gpu_test_utils
import pytest
import torch
from vllm_test_utils import (
    _qwen38_fp8_gemm,
    assert_no_weight_sized_copies,
    run_aiter_test_in_subprocess,
)

pytestmark = [pytest.mark.integration, pytest.mark.rocm]


@pytest.mark.skipif(torch.version.hip is None, reason="PyTorch ROCm build required")
def test_native_aiter_padded_weight_hip_graph(request, monkeypatch, vllm_device):
    """Poisoned row padding must stay unread and untouched through real replay.

    Each dot product has two 128-element constant blocks, with independent
    activation scales per row and weight scales per 128-column output block.
    The literal results below are exact scaled sums, not another GEMM backend.
    A dependent consumer captured on a nondefault stream checks ordering;
    changing both activations and their scales checks that replay reads live
    storage rather than a stale copy made while capturing.
    """
    gpu_test_utils.require_gpu(vllm_device, min_free_bytes=32 * 1024**2)
    arch = torch.cuda.get_device_properties(vllm_device).gcnArchName.split(":")[0]
    if arch != "gfx942":
        pytest.skip("native AITER FNUZ CK graph coverage requires gfx942")
    if run_aiter_test_in_subprocess(monkeypatch, request.node.nodeid):
        return

    with _qwen38_fp8_gemm("aiter", None), torch.cuda.device(vllm_device):
        from aiter.ops import gemm_op_a8w8
        from vllm._aiter_ops import rocm_aiter_ops

        ck_streams = []
        original_ck = gemm_op_a8w8.gemm_a8w8_blockscale_ck

        def ck(*args, **kwargs):
            """Observe successful native CK calls without replacing their execution."""
            result = original_ck(*args, **kwargs)
            ck_streams.append(torch.cuda.current_stream().cuda_stream)
            return result

        monkeypatch.setattr(gemm_op_a8w8, "gemm_a8w8_blockscale_ck", ck)
        device = torch.device("cuda", vllm_device)
        dtype = torch.float8_e4m3fnuz
        a_cpu = torch.empty(2, 256)
        a_cpu[0, :128], a_cpu[0, 128:] = 1, 2
        a_cpu[1, :128], a_cpu[1, 128:] = -1, 1
        b_cpu = torch.full((256, 384), float("nan"))
        b_cpu[:128, :128], b_cpu[:128, 128:256] = 1, -1
        b_cpu[128:, :128], b_cpu[128:, 128:256] = 2, 1
        a = a_cpu.to(device=device, dtype=dtype)
        weight_storage = b_cpu.to(device=device, dtype=dtype)
        b = weight_storage[:, :256]
        a_scale = torch.tensor([[0.5, 1.0], [1.0, 0.25]], device=device)
        b_scale = torch.tensor([[1.0, 0.5], [0.25, 2.0]], device=device)
        original_weight = weight_storage.view(torch.uint8).clone()
        original_scale = b_scale.clone()
        original_addresses = (b.data_ptr(), b_scale.data_ptr())
        expected = torch.tensor([[-64, 544], [-144, 0]], dtype=torch.bfloat16)
        expected = expected.repeat_interleave(128, dim=1)
        assert b.shape == (256, 256) and b.stride() == (384, 1)

        def gemm():
            return rocm_aiter_ops.gemm_a8w8_blockscale(
                a, b, a_scale, b_scale, [128, 128], output_dtype=torch.bfloat16
            )

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.cuda.stream(stream),
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True
            ) as profile,
        ):
            for _ in range(2):
                warm = gemm()
            warm_consumer = warm * 0.5
        stream.synchronize()
        events = profile.events()
        assert (
            sum(
                event.name == "vllm::rocm_aiter_gemm_a8w8_blockscale"
                for event in events
            )
            == 2
        )
        assert_no_weight_sized_copies(events, {(256, 256), (256, 384)})
        torch.testing.assert_close(warm.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(warm_consumer.cpu(), expected * 0.5, rtol=0, atol=0)
        assert ck_streams and all(value == stream.cuda_stream for value in ck_streams)

        graph = torch.cuda.CUDAGraph()
        before_capture = len(ck_streams)
        with (
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True
            ) as profile,
            torch.cuda.graph(graph, stream=stream),
        ):
            captured = gemm()
            consumed = captured * 0.5
        assert len(ck_streams) > before_capture
        assert_no_weight_sized_copies(profile.events(), {(256, 256), (256, 384)})

        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        torch.testing.assert_close(captured.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(consumed.cpu(), expected * 0.5, rtol=0, atol=0)

        a_cpu[0, :128], a_cpu[0, 128:] = 2, 1
        a_cpu[1, :128], a_cpu[1, 128:] = 1, -2
        updated_a = a_cpu.to(device=device, dtype=dtype)
        updated_scale = torch.tensor([[1.0, 0.5], [0.25, 1.0]], device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            a.copy_(updated_a)
            a_scale.copy_(updated_scale)
            graph.replay()
        stream.synchronize()
        expected = torch.tensor([[224, 256], [160, -496]], dtype=torch.bfloat16)
        expected = expected.repeat_interleave(128, dim=1)
        torch.testing.assert_close(captured.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(consumed.cpu(), expected * 0.5, rtol=0, atol=0)
        assert torch.equal(a.view(torch.uint8), updated_a.view(torch.uint8))
        assert torch.equal(a_scale, updated_scale)
        assert torch.equal(weight_storage.view(torch.uint8), original_weight)
        assert torch.equal(b_scale, original_scale)
        assert (b.data_ptr(), b_scale.data_ptr()) == original_addresses
        assert all(value == stream.cuda_stream for value in ck_streams)
