"""Exercise a Kashi-compiled graph on the simulated CUDA device."""

import pytest
import torch
from kashi.iree_backend import compile_iree_fx


@pytest.mark.pantheonsim
@pytest.mark.cuda
def test_kashi_gpu_smoke(tmp_path, monkeypatch):
    assert torch.version.cuda is not None
    assert torch.cuda.is_available()
    monkeypatch.setenv("KASHI_IREE_EXECUTION", "cuda")

    def backend(gm, _inputs):
        # The pinned IREE compiler has no sm_90 target; H100 executes sm_80 PTX.
        compilation = compile_iree_fx(gm, output_dir=tmp_path, cuda_target="sm_80")
        assert compilation.ptx_files
        return compilation.graph.forward

    def model(x):
        return torch.ops.aten.neg.default(torch.ops.aten.relu.default(x))

    run = torch.compile(model, backend=backend, fullgraph=True)
    result = run(torch.tensor([-2.0, 3.0], device="cuda"))
    assert result.device.type == "cuda"
    torch.testing.assert_close(result.cpu(), torch.tensor([0.0, -3.0]))
