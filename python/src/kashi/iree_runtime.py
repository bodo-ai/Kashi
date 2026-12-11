"""Execute partitioned IREE functions as FX calls on PyTorch tensors.

This code is triggered when KASHI_IREE_EXECUTION=iree is set. GPU DLPack
imports need explicit stream waits, and fresh results are copied into
PyTorch-owned storage. CPU buffers use host imports and synchronous copies.
"""

import ctypes
import operator
import os
import re
import threading
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import iree.runtime as rt
import numpy as np
import torch

from kashi.iree_reassembly import (
    _segment_functions,
    _segment_output_aliases,
    _segment_result_types,
)

_TENSOR_DTYPES = {
    "i1": torch.bool,
    "si8": torch.int8,
    "si16": torch.int16,
    "si32": torch.int32,
    "si64": torch.int64,
    "ui8": torch.uint8,
    "ui16": torch.uint16,
    "ui32": torch.uint32,
    "ui64": torch.uint64,
    "i8": torch.int8,
    "i16": torch.int16,
    "i32": torch.int32,
    "i64": torch.int64,
    "f16": torch.float16,
    "bf16": torch.bfloat16,
    "f32": torch.float32,
    "f64": torch.float64,
}

# Torch to HAL element types for importing host tensors; the inverse decodes
# results whose Torch type text names no dtype (for example list elements).
_HAL_DTYPES = {
    torch.bool: rt.HalElementType.BOOL_8,
    torch.int8: rt.HalElementType.SINT_8,
    torch.int16: rt.HalElementType.SINT_16,
    torch.int32: rt.HalElementType.SINT_32,
    torch.int64: rt.HalElementType.SINT_64,
    torch.uint8: rt.HalElementType.UINT_8,
    torch.uint16: rt.HalElementType.UINT_16,
    torch.uint32: rt.HalElementType.UINT_32,
    torch.uint64: rt.HalElementType.UINT_64,
    torch.float16: rt.HalElementType.FLOAT_16,
    torch.bfloat16: rt.HalElementType.BFLOAT_16,
    torch.float32: rt.HalElementType.FLOAT_32,
    torch.float64: rt.HalElementType.FLOAT_64,
}
_HAL_RESULT_DTYPES = {
    element_type: dtype for dtype, element_type in _HAL_DTYPES.items()
}
# IREE reports signless integer results as INT_*, which decode as signed Torch
# types. Unsigned dtypes are restored only from an explicit Torch result type
# (see _result_dtype), never from a bare HAL view.
_HAL_RESULT_DTYPES.update(
    {
        rt.HalElementType.INT_8: torch.int8,
        rt.HalElementType.INT_16: torch.int16,
        rt.HalElementType.INT_32: torch.int32,
        rt.HalElementType.INT_64: torch.int64,
    }
)

# Alignment that generated CPU dispatches declare for their bindings
# (stream.alignment = 64); host memory imported into IREE must satisfy it.
_HOST_IMPORT_ALIGNMENT = 64


def _result_dtype(type_text: str):
    """Extract a Torch tensor dtype; refuse incomplete or unsupported metadata."""
    if not type_text.startswith(("!torch.vtensor", "!torch.tensor")):
        return None
    match = re.fullmatch(r"!torch\.(?:v)?tensor<.*?,\s*([a-z0-9]+)>", type_text)
    if match is None or match.group(1) not in _TENSOR_DTYPES:
        raise NotImplementedError(f"Unsupported IREE output tensor type: {type_text}")
    return _TENSOR_DTYPES[match.group(1)]


_HIP_DRIVER_LOCK = threading.Lock()


def _hip_runtime_driver():
    """Create an uncached IREE driver using PyTorch's loaded HIP library."""
    from kashi.iree_hip import _hip_library

    library = _hip_library()._name
    # IREE's Python binding accepts no driver options. Its HIP factory reads
    # this environment variable during creation, so serialize our temporary
    # override and avoid a cached driver that may already use another HIP.
    with _HIP_DRIVER_LOCK:
        previous = os.environ.get("IREE_HIP_DYLIB_PATH")
        os.environ["IREE_HIP_DYLIB_PATH"] = f"file:{library}"
        try:
            return rt._binding.create_hal_driver("hip")
        finally:
            if previous is None:
                os.environ.pop("IREE_HIP_DYLIB_PATH", None)
            else:
                os.environ["IREE_HIP_DYLIB_PATH"] = previous


def _hip_device_uuid(index: int) -> str:
    """Resolve a PyTorch logical ordinal through the process's HIP runtime."""
    from kashi.iree_hip import _hip_library

    hip = _hip_library()

    hip.hipDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    hip.hipDeviceGet.restype = ctypes.c_int
    hip.hipDeviceGetUuid.argtypes = [ctypes.c_void_p, ctypes.c_int]
    hip.hipDeviceGetUuid.restype = ctypes.c_int
    device = ctypes.c_int()
    status = hip.hipDeviceGet(ctypes.byref(device), index)
    if status:
        raise RuntimeError(f"hipDeviceGet failed for cuda:{index}: HIP error {status}")
    uuid = (ctypes.c_ubyte * 16)()
    status = hip.hipDeviceGetUuid(ctypes.byref(uuid), device)
    if status:
        raise RuntimeError(
            f"hipDeviceGetUuid failed for cuda:{index}: HIP error {status}"
        )
    return bytes(uuid).hex()


def _normalize_uuid(value, *, hip=False):
    """Normalize IREE UUID paths, including an optional HIP URI prefix."""
    text = str(value).lower()
    if hip:
        text = text.removeprefix("hip://")
    return text.removeprefix("gpu-").replace("-", "")


class _RuntimeModule:
    """Share per-device VM contexts and exported functions among all segments."""

    def __init__(self, path: Path, device: str | None, names: tuple[str, ...]):
        """Record the persistent VMFB, device hint, and compiled exports."""
        self.path = Path(path)
        self.device = torch.device(device) if device is not None else None
        self.names = names
        self._instances = {}
        self._lock = threading.Lock()

    def instance(self, index: int | str):
        """Get a cached IREE device and exports for CPU or a GPU index.

        PyTorch calls ROCm devices cuda:N too. HIP's logical ordinal already
        reflects its visibility masks; its UUID identifies the same device in
        IREE even if IREE enumerates devices in a different order.
        """
        with self._lock:
            if index in self._instances:
                return self._instances[index]
            # The local-task driver has one host device, so no UUID matching.
            if index == "cpu":
                device = rt.get_driver("local-task").create_default_device()
                config = rt.Config(device=device)
                module = rt.VmModule.mmap(config.vm_instance, str(self.path))
                bound = rt.load_vm_module(module, config=config)
                instance = (device, bound, {name: bound[name] for name in self.names})
                self._instances[index] = instance
                return instance
            properties = torch.cuda.get_device_properties(index)
            is_hip = bool(torch.version.hip)
            driver_name = "hip" if is_hip else "cuda"
            reported_uuid = getattr(properties, "uuid", None)
            if is_hip:
                # HIP and IREE load the same runtime; never interpret visibility
                # environment variables as physical indexes ourselves.
                uuid = _hip_device_uuid(index)
                if (
                    reported_uuid is not None
                    and _normalize_uuid(reported_uuid, hip=True) != uuid
                ):
                    raise RuntimeError(
                        f"PyTorch and HIP UUIDs disagree for cuda:{index}: "
                        f"{reported_uuid} != {uuid}"
                    )
            else:
                uuid = reported_uuid
                if uuid is None:
                    raise RuntimeError(
                        f"PyTorch did not report a UUID for cuda:{index}"
                    )

            driver = _hip_runtime_driver() if is_hip else rt.get_driver(driver_name)
            devices = [
                info
                for info in driver.query_available_devices()
                if _normalize_uuid(info["path"], hip=is_hip)
                == _normalize_uuid(uuid, hip=is_hip)
            ]
            if len(devices) != 1:
                raise RuntimeError(
                    f"Cannot uniquely match PyTorch cuda:{index} ({uuid}) "
                    f"to an IREE {driver_name.upper()} device"
                )
            device = driver.create_device(devices[0], params=None)
            config = rt.Config(device=device)
            module = rt.VmModule.mmap(config.vm_instance, str(self.path))
            bound = rt.load_vm_module(module, config=config)
            functions = {name: bound[name] for name in self.names}
            instance = (device, bound, functions)
            self._instances[index] = instance
            return instance

    def device_index(self, args) -> int | str:
        """Choose the input device, or require an explicit scalar-only hint."""
        devices = set()

        def visit(value):
            """Collect tensor devices from nested segment arguments."""
            if isinstance(value, torch.Tensor):
                if value.device.type == "cpu":
                    devices.add("cpu")
                elif value.device.type == "cuda" and value.device.index is not None:
                    devices.add(value.device.index)
                else:
                    raise RuntimeError(
                        f"Unsupported IREE tensor device: {value.device}"
                    )
            elif isinstance(value, (tuple, list)):
                for item in value:
                    visit(item)

        for arg in args:
            visit(arg)
        if len(devices) > 1:
            raise RuntimeError(
                f"IREE segment received tensors on multiple devices: {devices}"
            )
        # Tensor devices decide; a hint may only confirm them, and covers
        # segments whose arguments are all scalars.
        if devices:
            index = next(iter(devices))
            if self.device is not None and (index == "cpu") != (
                self.device.type == "cpu"
            ):
                raise RuntimeError(
                    "IREE segment tensor device does not match its device hint"
                )
            return index
        if self.device is not None and self.device.type == "cpu":
            return "cpu"
        if (
            self.device is not None
            and self.device.type == "cuda"
            and self.device.index is not None
        ):
            return self.device.index
        raise RuntimeError(
            "IREE segment without tensor inputs requires an explicit CPU or CUDA device index"
        )


class _SegmentTarget:
    """An FX-callable target retaining its shared VM runtime and signature."""

    def __init__(
        self,
        runtime: _RuntimeModule,
        name: str,
        inputs: int,
        output_types,
        output_aliases,
    ):
        """Record the export signature and its source-level result identities."""
        self.runtime = runtime
        self.name = name
        self.inputs = inputs
        self.output_types = tuple(output_types)
        self.output_aliases = tuple(output_aliases)
        self.outputs = len(self.output_types)
        self.__name__ = name
        self.__module__ = __name__

    def __call__(self, *args):
        """Execute the synchronous VM export and return its flat live-outs."""
        if len(args) != self.inputs:
            raise RuntimeError(
                f"{self.name} expected {self.inputs} arguments, got {len(args)}"
            )
        index = self.runtime.device_index(args)
        with nullcontext() if index == "cpu" else torch.cuda.device(index):
            if index != "cpu" and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "IREE runtime execution does not support CUDA graph capture"
                )
            device, _bound, functions = self.runtime.instance(index)
            stream = None if index == "cpu" else torch.cuda.current_stream(index)
            imports = []
            converted = [_import_argument(arg, device, imports) for arg in args]
            # GPU imported buffers do not carry a producer fence; CPU imports
            # are immediately visible and have no PyTorch stream to wait for.
            if stream is not None:
                stream.synchronize()
            result = functions[self.name](*converted)
            if self.outputs == 0:
                if result is not None:
                    raise RuntimeError(f"{self.name} returned an unexpected result")
                return ()
            if self.outputs == 1:
                result = (result,)
            elif not isinstance(result, tuple) or len(result) != self.outputs:
                raise RuntimeError(
                    f"{self.name} returned an incorrect number of results"
                )
            return _export_results(
                result,
                device,
                index,
                stream,
                self.output_types,
                output_aliases=self.output_aliases,
                source_args=args,
            )


class _SegmentHandler:
    """Splice one executable segment call into the reconstructed FX graph."""

    def __init__(self, target: _SegmentTarget):
        """Retain the executable call target and its result count."""
        self.target = target

    def __call__(self, graph, args) -> list:
        """Add the executable call and expose each live-out in source order."""
        if len(args) != self.target.inputs:
            raise ValueError(f"{self.target.name} has an incorrect live-in count")
        call = graph.call_function(self.target, tuple(args))
        return [
            graph.call_function(operator.getitem, (call, i))
            for i in range(self.target.outputs)
        ]


def _import_argument(value, device, imports):
    """Import dense tensor storage and recursively preserve segment arguments.

    Non-contiguous tensors are packed; original and packed views are retained
    until the synchronous invocation finishes so input aliases remain valid.
    """
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            raise NotImplementedError(
                f"IREE cannot import tensor layout {value.layout}"
            )
        packed = value.detach().resolve_conj().resolve_neg().contiguous()
        if value.device.type == "cpu":
            try:
                element_type = _HAL_DTYPES[value.dtype]
            except KeyError as error:
                raise NotImplementedError(
                    f"Unsupported IREE input dtype: {value.dtype}"
                ) from error
            # Generated CPU kernels assume aligned bindings and use aligned
            # vector loads, so a misaligned pointer faults (SIGSEGV) inside the
            # kernel instead of raising. `.contiguous()` returns a sliced view
            # unchanged, so check the pointer that is actually imported.
            misalignment = packed.data_ptr() % _HOST_IMPORT_ALIGNMENT
            if misalignment:
                raise NotImplementedError(
                    f"IREE CPU execution requires {_HOST_IMPORT_ALIGNMENT}-byte "
                    f"aligned tensor storage, but this tensor starts "
                    f"{misalignment} bytes past an aligned address; "
                    "pass a .clone() of it instead"
                )
            # Keep the Python buffer and HAL wrapper alive: the local allocator
            # borrows the PyTorch allocation and does not own it.
            data = packed.reshape(-1).view(torch.uint8).numpy()
            buffer = device.allocator.import_host_allocation(
                data,
                memory_type=int(
                    rt.MemoryType.HOST_LOCAL | rt.MemoryType.DEVICE_VISIBLE
                ),
                allowed_usage=int(rt.BufferUsage.DEFAULT),
            )
            buffer_view = rt.HalBufferView(buffer, tuple(packed.shape), element_type)
            imports.append((value, packed, data, buffer))
        else:
            capsule = torch.utils.dlpack.to_dlpack(packed)
            buffer_view = device.from_dlpack_capsule(capsule)
            imports.append((value, packed))
        return buffer_view
    if isinstance(value, (tuple, list)):
        return type(value)(_import_argument(item, device, imports) for item in value)
    if isinstance(value, (bool, torch.SymBool)):
        # IREE's dynamic argument packer recognizes int, not Python bool.
        return int(value)
    if isinstance(value, (int, torch.SymInt)):
        return int(value)
    if isinstance(value, (float, torch.SymFloat)):
        return float(value)
    raise TypeError(f"Unsupported IREE segment argument: {type(value).__name__}")


def _pool_result(value, dtype, boolean, pooled):
    """Collect HAL views for copying without retaining them in a closure cycle."""
    if isinstance(value, rt.VmRef):
        view = value.deref(rt.HalBufferView, True)
        if view is not None:
            value = view
        else:
            vm_list = value.deref(rt.VmVariantList, True)
            if vm_list is None:
                raise TypeError("Unsupported IREE VM result reference")
            return [
                _pool_result(vm_list.get_variant(i), dtype, boolean, pooled)
                for i in range(len(vm_list))
            ]
    if isinstance(value, rt.DeviceArray):
        value = value._buffer_view
    if isinstance(value, rt.HalBufferView):
        # Container metadata may omit element types; use the HAL view in
        # that case, while explicit Torch types retain unsignedness.
        if dtype is None:
            dtype = _HAL_RESULT_DTYPES.get(value.element_type)
            if dtype is None:
                raise NotImplementedError(
                    f"Unsupported IREE tensor element type: {value.element_type}"
                )
        position = len(pooled)
        pooled.append((value, dtype))
        return _PooledResult(position)
    if isinstance(value, (tuple, list)):
        return type(value)(_pool_result(item, dtype, boolean, pooled) for item in value)
    if isinstance(value, (int, float, bool)) or value is None:
        # VM integer results arrive as Python ints; restore bools for Torch bool types.
        return bool(value) if boolean and value is not None else value
    raise TypeError(f"Unsupported IREE result: {type(value).__name__}")


def _export_results(
    results,
    device,
    index: int | str,
    stream,
    output_types,
    output_aliases,
    source_args,
):
    """Export VM results, preserving SSA aliases and PyTorch ownership.

    Fresh CPU and GPU results are copied into independent PyTorch storage.
    GPU copies synchronize because PyTorch cannot track IREE-owned memory.
    """
    pooled = []

    dtypes = [_result_dtype(type_text) for type_text in output_types]
    converted = []
    for result, dtype, type_text, alias in zip(
        results, dtypes, output_types, output_aliases, strict=True
    ):
        boolean = type_text == "!torch.bool" or type_text == "!torch.list<bool>"
        converted.append(
            _pool_result(result, dtype, boolean, pooled) if alias is None else None
        )

    pooled_outputs = []
    for view, dtype in pooled:
        output = torch.empty(
            tuple(view.shape),
            dtype=dtype,
            device="cpu" if index == "cpu" else f"cuda:{index}",
        )
        if view.byte_length != output.numel() * output.element_size():
            raise RuntimeError("IREE pooled result has an incompatible byte length")
        if index == "cpu":
            # Map bytes rather than NumPy dtypes: NumPy cannot represent bf16,
            # and the copy must outlive the mapped IREE allocation.
            if view.byte_length:
                data = view.map().asarray((view.byte_length,), np.dtype(np.uint8))
                output.reshape(-1).view(torch.uint8).copy_(torch.from_numpy(data))
            pooled_outputs.append(output)
            continue
        # The IREE copy runs on its own stream, so first complete work ordered
        # before this allocation on PyTorch's stream and then wait for the copy.
        stream.synchronize()
        imported = device.from_dlpack_capsule(torch.utils.dlpack.to_dlpack(output))
        source = view.get_buffer()
        if source.byte_length() != view.byte_length:
            raise NotImplementedError(
                "IREE pooled result uses a nontrivial buffer view"
            )
        semaphore = device.create_semaphore(0)
        device.queue_copy(
            source, imported.get_buffer(), [(semaphore, 0)], [(semaphore, 1)]
        )
        rt.HalFence.create_at(semaphore, 1).wait()
        pooled_outputs.append(output)

    def replace(value):
        """Replace pending-output markers by their PyTorch-owned tensors."""
        if isinstance(value, _PooledResult):
            return pooled_outputs[value.position]
        if isinstance(value, (tuple, list)):
            return type(value)(replace(item) for item in value)
        return value

    # Resolve aliases only after pooled tensors exist, so an aliased output
    # returns the very same tensor object as the output it refers to.
    resolved = []
    for value, alias in zip(converted, output_aliases, strict=True):
        if alias is not None and alias[0] == "input":
            resolved.append(source_args[alias[1]])
        elif alias is not None and alias[0] == "output":
            resolved.append(resolved[alias[1]])
        else:
            resolved.append(replace(value))
    return tuple(resolved)


class _PooledResult:
    """Mark an IREE tensor result until copied into PyTorch-owned storage."""

    def __init__(self, position: int):
        """Record the pooled buffer's position in the conversion batch."""
        self.position = position


def runtime_segment_handlers(
    vmfb_path: Path, partitioned_module, *, device: str | None = None
) -> dict[str, Callable]:
    """Create VMFB handlers using signatures and aliases from native IR.

    Each handler accepts ``(graph, args)`` and returns the segment's flat FX
    live-outs. The first call on a device loads and caches its VM context.
    Scalar-only segments require an explicit ``cpu`` or ``cuda:N`` hint.
    Stream waits preclude GPU graph capture.
    """
    functions = _segment_functions(partitioned_module)
    runtime = _RuntimeModule(vmfb_path, device, tuple(functions))
    return {
        name: _SegmentHandler(
            _SegmentTarget(
                runtime,
                name,
                len(function.regions[0].blocks[0].arguments),
                _segment_result_types(function),
                _segment_output_aliases(function),
            )
        )
        for name, function in functions.items()
    }
