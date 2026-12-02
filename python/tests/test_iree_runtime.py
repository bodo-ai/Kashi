"""Exercise the runtime segment bridge with compiled CUDA and HIP VM functions."""

import ctypes
import gc
from types import SimpleNamespace

import pytest
import torch

compiler = pytest.importorskip("iree.compiler")
pytest.importorskip("iree.runtime")

from kashi import iree_runtime
from kashi.iree_runtime import runtime_segment_handlers

MODULE = r"""
module {
  func.func @segment_0(%x: tensor<?x?xf32>, %n: i64)
      -> (tensor<?x?xf32>, tensor<?x?xf32>, tensor<?x?xf32>, i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %d0 = tensor.dim %x, %c0 : tensor<?x?xf32>
    %d1 = tensor.dim %x, %c1 : tensor<?x?xf32>
    %empty = tensor.empty(%d0, %d1) : tensor<?x?xf32>
    %one = arith.constant 1.0 : f32
    %y = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%x : tensor<?x?xf32>) outs(%empty : tensor<?x?xf32>) {
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %one : f32
      linalg.yield %sum : f32
    } -> tensor<?x?xf32>
    return %y, %y, %x, %n : tensor<?x?xf32>, tensor<?x?xf32>, tensor<?x?xf32>, i64
  }
  func.func @segment_1(%n: i64) -> i64 {
    return %n : i64
  }
}
"""


@pytest.fixture(scope="module")
def compiled_module(tmp_path_factory):
    """Compile a real VMFB with dynamic tensors and multiple result types."""
    from iree.compiler import ir

    if torch.version.hip:
        arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
        arch = arch.split(":", 1)[0]
        backend, flags = "rocm", [f"--iree-rocm-target={arch}"]
    else:
        major, minor = torch.cuda.get_device_capability()
        backend, flags = "cuda", [f"--iree-cuda-target=sm_{major}{minor}"]
    blob = compiler.compile_str(
        MODULE, input_type="none", target_backends=[backend], extra_args=flags
    )
    path = tmp_path_factory.mktemp("runtime") / "module.vmfb"
    path.write_bytes(blob)
    signatures = ir.Module.parse(
        """
module {
  func.func @segment_0(%x: !torch.vtensor<[?,?],f32>, %n: !torch.int) -> (!torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],f32>, !torch.int) {
    %y = torch.aten.relu %x : !torch.vtensor<[?,?],f32> -> !torch.vtensor<[?,?],f32>
    return %y, %y, %x, %n : !torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],f32>, !torch.int
  }
  func.func @segment_1(%n: !torch.int) -> !torch.int {
    return %n : !torch.int
  }
}
""",
        ir.Context(),
    )
    return path, signatures


def _build_graph(handler, arity):
    """Build a runnable FX graph around the real segment handler."""
    graph = torch.fx.Graph()
    inputs = [graph.placeholder(f"arg{i}") for i in range(arity)]
    results = handler(graph, inputs)
    graph.output(tuple(results))
    return torch.fx.GraphModule(torch.nn.Module(), graph)


def _mock_runtime(monkeypatch, devices):
    """Keep device selection real while replacing IREE's external resources."""

    class Driver:
        def __init__(self):
            self.created = []

        def query_available_devices(self):
            return devices

        def create_device(self, info, params=None):
            self.created.append(info)
            return object()

    from kashi import iree_hip

    monkeypatch.setattr(
        iree_hip, "_hip_library", lambda: SimpleNamespace(_name="libamdhip64.so.6")
    )
    driver = Driver()
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index: SimpleNamespace()
    )
    requested = []
    monkeypatch.setattr(
        iree_runtime.rt, "get_driver", lambda name: requested.append(name) or driver
    )
    monkeypatch.setattr(
        iree_runtime.rt._binding,
        "create_hal_driver",
        lambda name: requested.append(name) or driver,
    )
    monkeypatch.setattr(
        iree_runtime.rt, "Config", lambda device: SimpleNamespace(vm_instance=object())
    )
    monkeypatch.setattr(
        iree_runtime.rt, "VmModule", SimpleNamespace(mmap=lambda *_: object())
    )
    monkeypatch.setattr(
        iree_runtime.rt, "load_vm_module", lambda *_, **__: {"segment": object()}
    )
    return driver, requested


def test_hip_iree_driver_uses_pytorch_library(monkeypatch):
    """IREE must not import PyTorch memory into a different system HIP runtime."""
    import os

    from kashi import iree_hip

    monkeypatch.setattr(torch.version, "hip", "7.15")
    monkeypatch.setenv("IREE_HIP_DYLIB_PATH", "previous")
    monkeypatch.setattr(
        iree_runtime,
        "_hip_device_uuid",
        lambda index: "00112233445566778899aabbccddeeff",
    )
    driver, _ = _mock_runtime(
        monkeypatch, [{"path": "GPU-00112233-4455-6677-8899-aabbccddeeff"}]
    )
    monkeypatch.setattr(
        iree_hip, "_hip_library", lambda: SimpleNamespace(_name="libamdhip64.so.7")
    )
    selected = []

    def create(name):
        selected.append((name, os.environ.get("IREE_HIP_DYLIB_PATH")))
        return driver

    monkeypatch.setattr(iree_runtime.rt._binding, "create_hal_driver", create)
    iree_runtime._RuntimeModule("module.vmfb", None, ()).instance(0)
    assert selected == [("hip", "file:libamdhip64.so.7")]
    assert os.environ["IREE_HIP_DYLIB_PATH"] == "previous"


def test_hip_matches_logical_device_uuid_not_iree_order(monkeypatch):
    """Masked/reordered HIP ordinals must not select the same-position IREE device."""
    monkeypatch.setattr(torch.version, "hip", "6.2")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "3,1")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "4,3,2,1")
    expected = {"path": "hip://GPU-00112233-4455-6677-8899-aabbccddeeff"}
    other = {"path": "GPU-ffeeddcc-bbaa-9988-7766-554433221100"}
    driver, requested = _mock_runtime(monkeypatch, [other, expected])
    seen = []

    def hip_uuid(index):
        seen.append(index)
        return (
            "00112233445566778899aabbccddeeff"
            if index == 0
            else "ffeeddccbbaa99887766554433221100"
        )

    monkeypatch.setattr(iree_runtime, "_hip_device_uuid", hip_uuid)
    runtime = iree_runtime._RuntimeModule("module.vmfb", None, ("segment",))
    first = runtime.instance(0)
    assert runtime.instance(0) is first
    assert runtime.instance(1) is not first
    assert requested == ["hip", "hip"]
    assert driver.created == [expected, other]
    assert seen == [0, 1]


@pytest.mark.parametrize(
    "paths", [[], ["GPU-00112233-4455-6677-8899-aabbccddeeff"] * 2]
)
def test_hip_rejects_missing_or_ambiguous_device_match(monkeypatch, paths):
    monkeypatch.setattr(torch.version, "hip", "6.2")
    monkeypatch.setattr(
        iree_runtime,
        "_hip_device_uuid",
        lambda index: "00112233445566778899aabbccddeeff",
    )
    driver, _ = _mock_runtime(monkeypatch, [{"path": path} for path in paths])
    with pytest.raises(RuntimeError, match="uniquely match"):
        iree_runtime._RuntimeModule("module.vmfb", None, ()).instance(1)
    assert not driver.created


def test_hip_rejects_disagreement_with_torch_uuid(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.2")
    monkeypatch.setattr(
        iree_runtime,
        "_hip_device_uuid",
        lambda index: "00112233445566778899aabbccddeeff",
    )
    driver, _ = _mock_runtime(monkeypatch, [])
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(uuid="GPU-ffeeddcc-bbaa-9988-7766-554433221100"),
    )
    with pytest.raises(RuntimeError, match="UUIDs disagree"):
        iree_runtime._RuntimeModule("module.vmfb", None, ()).instance(0)
    assert not driver.created


def test_hip_accepts_matching_torch_uuid(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.2")
    monkeypatch.setattr(
        iree_runtime,
        "_hip_device_uuid",
        lambda index: "00112233445566778899aabbccddeeff",
    )
    expected = {"path": "GPU-00112233-4455-6677-8899-aabbccddeeff"}
    driver, _ = _mock_runtime(monkeypatch, [expected])
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(uuid="GPU-00112233-4455-6677-8899-AABBCCDDEEFF"),
    )
    iree_runtime._RuntimeModule("module.vmfb", None, ()).instance(0)
    assert driver.created == [expected]


def test_cuda_still_matches_torch_uuid(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    expected = {"path": "00112233-4455-6677-8899-aabbccddeeff"}
    driver, requested = _mock_runtime(monkeypatch, [expected])
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(uuid="GPU-00112233-4455-6677-8899-AABBCCDDEEFF"),
    )
    iree_runtime._RuntimeModule("module.vmfb", None, ()).instance(0)
    assert requested == ["cuda"]
    assert driver.created == [expected]


def test_cuda_requires_torch_uuid(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    driver, _ = _mock_runtime(monkeypatch, [])
    with pytest.raises(RuntimeError, match="did not report a UUID"):
        iree_runtime._RuntimeModule("module.vmfb", None, ()).instance(0)
    assert not driver.created


class _HipFunction:
    def __init__(self, func):
        self.func = func

    def __call__(self, *args):
        return self.func(*args)


def test_hip_uuid_uses_logical_ordinal_and_native_handle(monkeypatch):
    """Do not rely on a PyTorch UUID property or visible-device strings."""
    monkeypatch.setattr(torch.version, "hip", "7.15")

    def get_device(output, ordinal):
        assert ordinal == 1
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = 7
        return 0

    def get_uuid(output, device):
        assert device.value == 7
        ctypes.memmove(output, bytes.fromhex("00112233445566778899aabbccddeeff"), 16)
        return 0

    library = SimpleNamespace(
        hipDeviceGet=_HipFunction(get_device), hipDeviceGetUuid=_HipFunction(get_uuid)
    )
    monkeypatch.setattr(iree_runtime.ctypes, "CDLL", lambda name: library)
    assert iree_runtime._hip_device_uuid(1) == "00112233445566778899aabbccddeeff"


@pytest.mark.parametrize("operation", ["hipDeviceGet", "hipDeviceGetUuid"])
def test_hip_uuid_propagates_native_errors(monkeypatch, operation):
    monkeypatch.setattr(torch.version, "hip", "7.15")

    def status(name):
        return _HipFunction(lambda *_: 23 if operation == name else 0)

    library = SimpleNamespace(
        hipDeviceGet=status("hipDeviceGet"), hipDeviceGetUuid=status("hipDeviceGetUuid")
    )
    monkeypatch.setattr(iree_runtime.ctypes, "CDLL", lambda name: library)
    with pytest.raises(RuntimeError, match=operation + ".*23"):
        iree_runtime._hip_device_uuid(1)


def test_hip_uuid_reports_missing_library(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.15")

    def missing_library(name):
        raise OSError("not found")

    monkeypatch.setattr(iree_runtime.ctypes, "CDLL", missing_library)
    with pytest.raises(RuntimeError, match="requires .*amdhip64"):
        iree_runtime._hip_device_uuid(0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_runtime_dynamic_results_alias_and_lifetime(compiled_module):
    """Dynamic results, input aliases, and retained IREE storage survive the call."""
    path, partition = compiled_module
    handlers = runtime_segment_handlers(path, partition)
    assert "segment_2" not in handlers
    graph = _build_graph(handlers["segment_0"], 2)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for rows in (7, 3):
            backing = torch.arange(rows * 5 + 2, dtype=torch.float32, device="cuda")
            source = backing[1:-1].reshape(rows, 5)
            result, result_alias, alias, scalar = graph(source, rows)
            assert result.device == source.device and result.dtype == torch.float32
            assert result.shape == source.shape and scalar == rows
            torch.testing.assert_close(result, source + 1)
            result_alias.add_(2)
            torch.testing.assert_close(result, source + 3)
            result_alias.sub_(2)
            alias.add_(100)
            torch.testing.assert_close(source, alias)
        del graph, handlers, backing, source, alias, result_alias
        gc.collect()
        torch.testing.assert_close(
            result,
            torch.arange(2, 17, device="cuda", dtype=torch.float32).reshape(3, 5),
        )


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.version.cuda or not torch.cuda.is_available(),
    reason="CUDA device required",
)
def test_runtime_noncontiguous_passthrough_preserves_mutation(compiled_module):
    """Passing an imported strided tensor through a segment retains its alias."""
    path, partition = compiled_module
    graph = _build_graph(runtime_segment_handlers(path, partition)["segment_0"], 2)
    source = torch.arange(24, dtype=torch.float32, device="cuda").reshape(4, 6).t()
    result, _, alias, _ = graph(source, 5)
    torch.testing.assert_close(result, source + 1)
    alias.fill_(9)
    torch.testing.assert_close(source, torch.full_like(source, 9))


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.version.cuda or not torch.cuda.is_available(),
    reason="CUDA device required",
)
def test_runtime_keeps_fresh_results_independent(compiled_module):
    """Fresh source results do not alias even when IREE reuses storage."""
    from kashi.iree_runtime import _export_results

    path, partition = compiled_module
    handler = runtime_segment_handlers(path, partition)["segment_0"]
    index = torch.cuda.current_device()
    device, _, _ = handler.target.runtime.instance(index)
    stream = torch.cuda.current_stream(index)
    source = torch.arange(20, device="cuda", dtype=torch.float32)
    stream.synchronize()
    first = device.from_dlpack_capsule(torch.utils.dlpack.to_dlpack(source[2:12]))
    second = device.from_dlpack_capsule(torch.utils.dlpack.to_dlpack(source[7:17]))
    left, right = _export_results(
        (first, second),
        device,
        index,
        stream,
        ["!torch.vtensor<[10],f32>"] * 2,
        output_aliases=(None, None),
        source_args=(),
    )
    left[5:].fill_(42)
    torch.testing.assert_close(
        right, torch.arange(7, 17, device="cuda", dtype=torch.float32)
    )


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.version.cuda or not torch.cuda.is_available(),
    reason="CUDA device required",
)
def test_runtime_restores_unsigned_tensor_dtype(compiled_module):
    """Signless IREE bytes retain the unsigned Torch dtype and bit patterns."""
    from kashi.iree_runtime import _export_results

    path, partition = compiled_module
    handler = runtime_segment_handlers(path, partition)["segment_0"]
    index = torch.cuda.current_device()
    device, _, _ = handler.target.runtime.instance(index)
    stream = torch.cuda.current_stream(index)
    signed = torch.tensor([-1, 0, 1], dtype=torch.int8, device="cuda")
    stream.synchronize()
    view = device.from_dlpack_capsule(torch.utils.dlpack.to_dlpack(signed))
    (result,) = _export_results(
        (view,),
        device,
        index,
        stream,
        ["!torch.vtensor<[3],ui8>"],
        output_aliases=(None,),
        source_args=(),
    )
    assert result.dtype == torch.uint8
    torch.testing.assert_close(
        result, torch.tensor([255, 0, 1], dtype=torch.uint8, device="cuda")
    )


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.version.cuda or not torch.cuda.is_available(),
    reason="CUDA device required",
)
def test_runtime_requires_device_for_scalar_only_segment(compiled_module):
    """A scalar-only invocation must not pick an unrelated default GPU."""
    path, partition = compiled_module
    graph = _build_graph(runtime_segment_handlers(path, partition)["segment_1"], 1)
    with pytest.raises(RuntimeError, match="device"):
        graph(12)


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.version.cuda or not torch.cuda.is_available(),
    reason="CUDA device required",
)
def test_runtime_uses_explicit_device_for_scalar_only_segment(compiled_module):
    """Scalar-only segments can run when their device is explicitly known."""
    path, partition = compiled_module
    graph = _build_graph(
        runtime_segment_handlers(
            path, partition, device=f"cuda:{torch.cuda.current_device()}"
        )["segment_1"],
        1,
    )
    assert graph(12) == (12,)


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.version.cuda or not torch.cuda.is_available(),
    reason="CUDA device required",
)
def test_runtime_rejects_cuda_graph_capture(compiled_module):
    """The synchronous runtime bridge must fail before capture can deadlock."""
    path, partition = compiled_module
    graph = _build_graph(runtime_segment_handlers(path, partition)["segment_0"], 2)
    source = torch.ones((2, 2), device="cuda")
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture), pytest.raises(RuntimeError, match="capture"):
        graph(source, 2)
