"""Direct HIP launch validates the IREE ABI and uses PyTorch's stream."""

import ctypes
import json
import shutil

import pytest
import torch
from kashi.iree_hip import create_hip_kernel


def test_hip_driver_matches_pytorch_runtime_major(monkeypatch):
    """A different system HIP must not receive PyTorch's stream and pointers."""
    import kashi.iree_hip as hip

    class Function:
        def __call__(self, *_args):
            return 0

    class Library:
        def __getattr__(self, _name):
            return Function()

    loaded = []
    monkeypatch.setattr(hip, "_DRIVER", None)
    monkeypatch.setattr(torch.version, "hip", "7.15.26333")
    monkeypatch.setattr(hip.ctypes.util, "find_library", lambda _: "libamdhip64.so.5")
    monkeypatch.setattr(
        hip.ctypes, "CDLL", lambda name: loaded.append(name) or Library()
    )
    hip._driver()
    assert loaded == ["libamdhip64.so.7"]


def test_hip_module_cache_is_scoped_to_context(monkeypatch):
    """The same image cannot reuse a function loaded in another HIP context."""
    import kashi.iree_hip as hip

    class Driver:
        def __init__(self):
            self.loads = 0
            self.lookups = 0

        def hipModuleLoadData(self, module, image):
            self.loads += 1
            ctypes.cast(module, ctypes.POINTER(ctypes.c_void_p))[0] = 100 + self.loads
            return 0

        def hipModuleGetFunction(self, function, module, name):
            self.lookups += 1
            assert name == b"linked_entry"
            ctypes.cast(function, ctypes.POINTER(ctypes.c_void_p))[0] = (
                200 + self.lookups
            )
            return 0

    monkeypatch.setattr(hip, "_MODULES", {})
    monkeypatch.setattr(hip, "_FUNCTIONS", {})
    driver = Driver()
    first = hip._function_handle(driver, 10, b"hsaco", "linked_entry")
    again = hip._function_handle(driver, 10, b"hsaco", "linked_entry")
    other = hip._function_handle(driver, 20, b"hsaco", "linked_entry")
    assert first.value == again.value == 201
    assert other.value == 202
    assert (driver.loads, driver.lookups) == (2, 2)


def test_hip_driver_failures_are_reported(monkeypatch):
    """A failed module load is surfaced and not installed in the cache."""
    import kashi.iree_hip as hip

    class Driver:
        def hipModuleLoadData(self, module, image):
            return 209

        def hipGetErrorString(self, status):
            return b"invalid code object"

    monkeypatch.setattr(hip, "_MODULES", {})
    monkeypatch.setattr(hip, "_FUNCTIONS", {})
    with pytest.raises(RuntimeError, match="hipModuleLoadData.*invalid code object"):
        hip._function_handle(Driver(), 10, b"bad", "linked_entry")
    assert not hip._MODULES


def test_hip_launch_passes_grid_stream_and_parameters(monkeypatch):
    """The HIP driver receives the caller's stream and the original packed ABI."""
    import kashi.iree_hip as hip

    class Driver:
        def hipCtxGetCurrent(self, context):
            ctypes.cast(context, ctypes.POINTER(ctypes.c_void_p))[0] = 123
            return 0

        def hipModuleLoadData(self, module, image):
            assert ctypes.string_at(image, 5) == b"h\0aco"
            ctypes.cast(module, ctypes.POINTER(ctypes.c_void_p))[0] = 456
            return 0

        def hipModuleGetFunction(self, function, module, name):
            assert module.value == 456 and name == b"linked_entry"
            ctypes.cast(function, ctypes.POINTER(ctypes.c_void_p))[0] = 789
            return 0

        def hipModuleLaunchKernel(self, function, *args):
            assert function.value == 789
            assert args[:7] == (2, 3, 4, 64, 1, 1, 32)
            assert args[7].value == 999
            assert ctypes.cast(args[8][0], ctypes.POINTER(ctypes.c_uint64))[0] == 0x1234
            assert ctypes.cast(args[8][1], ctypes.POINTER(ctypes.c_uint32))[0] == 42
            assert args[9] is None
            return 0

    class Stream:
        cuda_stream = 999

    pointer = ctypes.c_uint64(0x1234)
    constant = ctypes.c_uint32(42)
    params = (ctypes.c_void_p * 2)(
        ctypes.addressof(pointer), ctypes.addressof(constant)
    )
    monkeypatch.setattr(hip, "_driver", lambda: Driver())
    monkeypatch.setattr(hip, "_MODULES", {})
    monkeypatch.setattr(hip, "_FUNCTIONS", {})
    hip._launch_hip(
        b"h\0aco", "linked_entry", 32, (2, 3, 4), (64, 1, 1), Stream(), params, "entry"
    )


@pytest.mark.rocm
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="PyTorch ROCm device required",
)
def test_direct_hsaco_on_current_stream_and_graph(tmp_path):
    """A real IREE HSACO runs on the caller's stream, including graph replay."""
    from kashi.iree_backend import compile_iree_fx

    class Add(torch.nn.Module):
        def forward(self, x):
            return x + x

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    graph = torch.export.export(Add(), (torch.zeros(4),)).graph_module
    compiled = compile_iree_fx(graph, output_dir=tmp_path, rocm_target=arch)
    ((executable, exports),) = json.loads(compiled.kernel_manifest.read_text()).items()
    ((export, record),) = exports.items()
    shutil.copy(compiled.kernel_manifest, tmp_path)
    shutil.copy(compiled.artifact_dir / record["file"], tmp_path)
    kernel = create_hip_kernel(executable, export, artifact_dir=tmp_path)
    options = {
        "workload": [],
        "argument_dims": [],
        "result_shapes": [[4]],
        "result_dtypes": [torch.float32],
        "tied_operands": [-1],
    }
    misaligned = torch.empty(5, device="cuda", dtype=torch.float32)[1:]
    with pytest.raises(NotImplementedError, match="alignment"):
        kernel(misaligned, **options)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.arange(4, device="cuda", dtype=torch.float32)
        result = kernel(x, **options) + 1
    stream.synchronize()
    torch.testing.assert_close(
        result.cpu(), torch.arange(4, dtype=torch.float32) * 2 + 1
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel(x, **options)
    x.fill_(3)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured.cpu(), torch.full((4,), 6.0))
