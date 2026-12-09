"""Exercise the segment bridge with real CPU, CUDA, and HIP VM functions."""

import ctypes
import gc
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gpu_test_utils import cuda_gpu_required, probe_cuda_target

compiler = pytest.importorskip("iree.compiler")
rt = pytest.importorskip("iree.runtime")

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
        target = probe_cuda_target(torch.cuda.get_device_capability())
        backend, flags = "cuda", [f"--iree-cuda-target={target}"]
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


@cuda_gpu_required
def test_runtime_noncontiguous_passthrough_preserves_mutation(compiled_module):
    """Passing an imported strided tensor through a segment retains its alias."""
    path, partition = compiled_module
    graph = _build_graph(runtime_segment_handlers(path, partition)["segment_0"], 2)
    source = torch.arange(24, dtype=torch.float32, device="cuda").reshape(4, 6).t()
    result, _, alias, _ = graph(source, 5)
    torch.testing.assert_close(result, source + 1)
    alias.fill_(9)
    torch.testing.assert_close(source, torch.full_like(source, 9))


@cuda_gpu_required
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


@cuda_gpu_required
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


@cuda_gpu_required
def test_runtime_requires_device_for_scalar_only_segment(compiled_module):
    """A scalar-only invocation must not pick an unrelated default GPU."""
    path, partition = compiled_module
    graph = _build_graph(runtime_segment_handlers(path, partition)["segment_1"], 1)
    with pytest.raises(RuntimeError, match="device"):
        graph(12)


@cuda_gpu_required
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


@cuda_gpu_required
def test_runtime_rejects_cuda_graph_capture(compiled_module):
    """The synchronous runtime bridge must fail before capture can deadlock."""
    path, partition = compiled_module
    graph = _build_graph(runtime_segment_handlers(path, partition)["segment_0"], 2)
    source = torch.ones((2, 2), device="cuda")
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture), pytest.raises(RuntimeError, match="capture"):
        graph(source, 2)


@pytest.fixture(scope="module")
def cpu_device():
    return rt.get_driver("local-task").create_default_device()


def test_cpu_runtime_rejects_cuda_hint_for_nested_cpu_tensor(tmp_path):
    runtime = iree_runtime._RuntimeModule(tmp_path / "segment.vmfb", "cuda:0", ())
    with pytest.raises(RuntimeError, match="does not match its device hint"):
        runtime.device_index(([1, (torch.ones(2, device="cpu"),)],))


def test_cpu_runtime_runs_scalar_only_segment(tmp_path):
    vmfb = compiler.compile_str(
        """
module {
  func.func @scalar(%flip: i32, %x: f32) -> (f32, i32) {
    %zero_i = arith.constant 0 : i32
    %zero_f = arith.constant 0.0 : f32
    %flip_bit = arith.cmpi ne, %flip, %zero_i : i32
    %negative = arith.negf %x : f32
    %value = arith.select %flip_bit, %negative, %x : f32
    %positive = arith.cmpf ogt, %value, %zero_f : f32
    %flag = arith.extui %positive : i1 to i32
    return %value, %flag : f32, i32
  }
}
""",
        input_type="none",
        target_backends=["llvm-cpu"],
        extra_args=["--iree-llvmcpu-target-cpu=generic"],
    )
    path = tmp_path / "scalar.vmfb"
    path.write_bytes(vmfb)
    runtime = iree_runtime._RuntimeModule(path, "cpu", ("scalar",))
    segment = iree_runtime._SegmentTarget(
        runtime, "scalar", 2, ("!torch.float", "!torch.bool"), (None, None)
    )

    value, positive = segment(True, 1.25)
    assert value == -1.25
    assert positive is False
    value, positive = segment(False, 2.75)
    assert value == 2.75
    assert positive is True


def test_cpu_runtime_imports_nested_tensor_and_scalar_arguments(cpu_device):
    source = torch.tensor([[1, -2], [3, 4]], dtype=torch.int16, device="cpu").T
    imports = []
    arguments = iree_runtime._import_argument(
        ([True, source], (0.25, False, -8)), cpu_device, imports
    )

    assert type(arguments) is tuple
    tensor_args, scalar_args = arguments
    assert type(tensor_args) is list
    assert type(scalar_args) is tuple
    enabled, view = tensor_args
    assert type(enabled) is int and enabled == 1
    scale, disabled, offset = scalar_args
    assert type(scale) is float and scale == 0.25
    assert type(disabled) is int and disabled == 0
    assert type(offset) is int and offset == -8
    assert view.shape == [2, 2]
    assert view.element_type == rt.HalElementType.SINT_16
    np.testing.assert_array_equal(
        view.map().asarray(view.shape, np.dtype(np.int16)), [[1, 3], [-2, 4]]
    )


def test_cpu_runtime_rejects_unsupported_arguments(cpu_device):
    source = torch.tensor([1 + 2j], dtype=torch.complex64, device="cpu")
    with pytest.raises(NotImplementedError, match=r"input dtype: torch\.complex64"):
        iree_runtime._import_argument(source, cpu_device, [])
    with pytest.raises(TypeError, match="segment argument: dict"):
        iree_runtime._import_argument({"scale": 0.5}, cpu_device, [])


@pytest.mark.parametrize(
    ("offset", "aligned"),
    [(0, True), (16, True), (1, False), (4, False), (15, False)],
    ids=["base", "64-bytes-in", "4-bytes-in", "16-bytes-in", "60-bytes-in"],
)
def test_cpu_runtime_import_requires_aligned_storage(cpu_device, offset, aligned):
    """A misaligned view must raise: IREE's CPU kernels would crash on it.

    Generated kernels assume 64-byte aligned bindings and use aligned vector
    loads, so importing a view that starts mid-allocation at a smaller
    alignment faults (SIGSEGV) inside the kernel instead of reporting an error.
    """
    base = torch.arange(128, dtype=torch.float32)
    # Slicing is a contiguous view: data_ptr moves by offset * 4 bytes, no copy.
    source = base[offset : offset + 32]
    assert (source.data_ptr() % 64 == 0) == aligned

    imports = []
    if not aligned:
        with pytest.raises(NotImplementedError, match="64-byte aligned"):
            iree_runtime._import_argument(source, cpu_device, imports)
        return
    view = iree_runtime._import_argument(source, cpu_device, imports)
    np.testing.assert_array_equal(
        view.map().asarray(view.shape, np.dtype(np.float32)), source.numpy()
    )


def _export_cpu_result(value, device, type_text):
    (result,) = iree_runtime._export_results(
        (value,), device, "cpu", None, (type_text,), (None,), ()
    )
    return result


def test_cpu_runtime_exports_owned_tensors_from_nested_vm_results(cpu_device):
    view = cpu_device.allocator.allocate_buffer_copy(
        rt.MemoryType.HOST_LOCAL | rt.MemoryType.DEVICE_VISIBLE,
        rt.BufferUsage.DEFAULT | rt.BufferUsage.MAPPING,
        cpu_device,
        np.array([-4, 9], dtype=np.int16),
        rt.HalElementType.INT_16,
    )
    nested = rt.VmVariantList(2)
    nested.push_ref(view.ref)
    nested.push_float(2.5)
    outer = rt.VmVariantList(2)
    outer.push_int(-11)
    outer.push_list(nested)

    result = _export_cpu_result(
        (outer.ref, [view.ref, None]),
        cpu_device,
        "!torch.tuple<list<any>, list<optional<vtensor>>>",
    )
    assert type(result) is tuple
    vm_items, python_items = result
    assert type(vm_items) is list and type(python_items) is list
    count, inner_items = vm_items
    assert type(count) is int and count == -11
    assert type(inner_items) is list
    first, scale = inner_items
    assert type(scale) is float and scale == 2.5
    second, absent = python_items
    assert absent is None

    view.get_buffer().fill_zero(0, view.byte_length)
    del view, outer, nested
    expected = torch.tensor([-4, 9], dtype=torch.int16, device="cpu")
    torch.testing.assert_close(first, expected)
    torch.testing.assert_close(second, expected)
    first.fill_(100)
    torch.testing.assert_close(second, expected)


def test_cpu_runtime_rejects_unsupported_results(cpu_device):
    opaque = rt.VmBuffer(8)
    with pytest.raises(TypeError, match="VM result reference"):
        _export_cpu_result(opaque.ref, cpu_device, "!torch.any")
    with pytest.raises(TypeError, match="result: str"):
        _export_cpu_result("unsupported", cpu_device, "!torch.any")


def test_cpu_runtime_rejects_unknown_hal_result_dtype(cpu_device):
    buffer = cpu_device.allocator.allocate_buffer(
        rt.MemoryType.HOST_LOCAL, rt.BufferUsage.DEFAULT, 8
    )
    view = rt.HalBufferView(buffer, (1,), rt.HalElementType.COMPLEX_64)
    with pytest.raises(NotImplementedError, match="tensor element type"):
        _export_cpu_result([view], cpu_device, "!torch.list<vtensor>")
