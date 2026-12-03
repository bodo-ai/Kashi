"""Execute partitioned IREE functions as FX calls on PyTorch CUDA tensors.

This code is triggered when KASHI_IREE_EXECUTION=iree is set.
IREE's Python DLPack bindings only exchange memory; they do not establish
stream dependencies. The synchronous VM export waits for IREE's completion,
while we explicitly wait for the caller's PyTorch stream before entering it.
Fresh results are copied device-to-device into PyTorch-owned storage before
returning: a foreign DLPack allocation has no PyTorch allocator stream tracking
and can otherwise be freed while an asynchronous consumer still uses it.
"""

import operator
import re
import threading
from collections.abc import Callable
from pathlib import Path

import iree.runtime as rt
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


def _result_dtype(type_text: str):
    """Extract a Torch tensor dtype; refuse incomplete or unsupported metadata."""
    if not type_text.startswith(("!torch.vtensor", "!torch.tensor")):
        return None
    match = re.fullmatch(r"!torch\.(?:v)?tensor<.*?,\s*([a-z0-9]+)>", type_text)
    if match is None or match.group(1) not in _TENSOR_DTYPES:
        raise NotImplementedError(f"Unsupported IREE output tensor type: {type_text}")
    return _TENSOR_DTYPES[match.group(1)]


class _RuntimeModule:
    """Share per-device VM contexts and exported functions among all segments."""

    def __init__(self, path: Path, device: str | None, names: tuple[str, ...]):
        """Record the persistent VMFB, device hint, and compiled exports."""
        self.path = Path(path)
        self.device = torch.device(device) if device is not None else None
        self.names = names
        self._instances = {}
        self._lock = threading.Lock()

    def instance(self, index: int):
        """Get a cached IREE device and bound exports for a PyTorch CUDA index.

        Match physical UUIDs rather than assuming IREE and PyTorch enumerate
        devices identically, particularly with CUDA_VISIBLE_DEVICES or MIG.
        IREE CUDA and PyTorch both use the CUDA device's primary context.
        """
        with self._lock:
            if index in self._instances:
                return self._instances[index]
            properties = torch.cuda.get_device_properties(index)
            uuid = getattr(properties, "uuid", None)
            if uuid is None:
                raise RuntimeError(f"PyTorch did not report a UUID for cuda:{index}")

            def normalize_uuid(value):
                """Normalize CUDA's optional GPU prefix and UUID separators."""
                return str(value).lower().removeprefix("gpu-").replace("-", "")

            driver = rt.get_driver("cuda")
            devices = [
                info
                for info in driver.query_available_devices()
                if normalize_uuid(info["path"]) == normalize_uuid(uuid)
            ]
            if len(devices) != 1:
                raise RuntimeError(
                    f"Cannot uniquely match PyTorch cuda:{index} ({uuid}) "
                    "to an IREE CUDA device"
                )
            device = driver.create_device(devices[0], params=None)
            config = rt.Config(device=device)
            module = rt.VmModule.mmap(config.vm_instance, str(self.path))
            bound = rt.load_vm_module(module, config=config)
            functions = {name: bound[name] for name in self.names}
            instance = (device, bound, functions)
            self._instances[index] = instance
            return instance

    def device_index(self, args) -> int:
        """Choose the actual input tensor device, or require an explicit hint."""
        devices = set()

        def visit(value):
            """Collect tensor devices from nested segment arguments."""
            if isinstance(value, torch.Tensor):
                if value.device.type != "cuda" or value.device.index is None:
                    raise RuntimeError(
                        f"IREE runtime requires CUDA tensors, got {value.device}"
                    )
                devices.add(value.device.index)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    visit(item)

        for arg in args:
            visit(arg)
        if len(devices) > 1:
            raise RuntimeError(
                f"IREE segment received tensors on multiple CUDA devices: {devices}"
            )
        if devices:
            return next(iter(devices))
        if (
            self.device is None
            or self.device.type != "cuda"
            or self.device.index is None
        ):
            raise RuntimeError(
                "IREE segment without CUDA tensor inputs requires an explicit CUDA device index"
            )
        return self.device.index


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
        with torch.cuda.device(index):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "IREE runtime execution does not support CUDA graph capture"
                )
            device, _bound, functions = self.runtime.instance(index)
            stream = torch.cuda.current_stream(index)
            imports = []
            converted = [_import_argument(arg, device, imports) for arg in args]
            # Imported buffers do not carry a producer fence. This wait also
            # covers any contiguous materializations enqueued above, and all
            # preceding custom-op mutations on this current PyTorch stream.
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
    """Import tensors with DLPack and recursively preserve integer lists.

    IREE's HAL buffer views require dense row-major storage. A non-contiguous
    tensor is packed on the GPU; the original and packed views are retained so
    returned input aliases can be restored rather than silently detached.
    """
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            raise NotImplementedError(
                f"IREE cannot import tensor layout {value.layout}"
            )
        packed = value.detach().resolve_conj().resolve_neg().contiguous()
        capsule = torch.utils.dlpack.to_dlpack(packed)
        buffer_view = device.from_dlpack_capsule(capsule)
        imports.append((value, packed))
        return buffer_view
    if isinstance(value, (tuple, list)):
        return type(value)(_import_argument(item, device, imports) for item in value)
    if isinstance(value, (int, torch.SymInt)):
        return int(value)
    raise TypeError(f"Unsupported IREE segment argument: {type(value).__name__}")


def _export_results(
    results,
    device,
    index: int,
    stream,
    output_types,
    output_aliases,
    source_args,
):
    """Export VM results, preserving aliases and safe CUDA allocation lifetime.

    Exact source SSA identities restore repeated results and input aliases.
    Fresh outputs are copied into PyTorch-owned CUDA storage and synchronized:
    PyTorch's allocator cannot track asynchronous uses of IREE-owned memory.
    No tensor data passes through host memory.
    """
    pooled = []

    def convert(value, dtype):
        """Convert IREE values to scalars, containers, or pending tensor copies."""
        if isinstance(value, rt.VmRef):
            view = value.deref(rt.HalBufferView, True)
            if view is not None:
                value = view
            else:
                vm_list = value.deref(rt.VmVariantList, True)
                if vm_list is None:
                    raise TypeError("Unsupported IREE VM result reference")
                return [
                    convert(vm_list.get_variant(i), dtype) for i in range(len(vm_list))
                ]
        if isinstance(value, rt.DeviceArray):
            value = value._buffer_view
        if isinstance(value, rt.HalBufferView):
            # Fresh source results need independent PyTorch-owned storage even
            # if IREE shares their buffers or cannot export them via DLPack.
            if dtype is None:
                raise NotImplementedError(
                    "Missing Torch dtype metadata for IREE tensor result"
                )
            position = len(pooled)
            pooled.append((value, dtype))
            return _PooledResult(position)
        if isinstance(value, (tuple, list)):
            return type(value)(convert(item, dtype) for item in value)
        if isinstance(value, (int, float, bool)) or value is None:
            return value
        raise TypeError(f"Unsupported IREE result: {type(value).__name__}")

    dtypes = [_result_dtype(type_text) for type_text in output_types]
    converted = []
    for result, dtype, alias in zip(results, dtypes, output_aliases, strict=True):
        if alias is not None and alias[0] == "input":
            converted.append(source_args[alias[1]])
        elif alias is not None and alias[0] == "output":
            converted.append(converted[alias[1]])
        else:
            converted.append(convert(result, dtype))

    pooled_outputs = []
    for view, dtype in pooled:
        output = torch.empty(tuple(view.shape), dtype=dtype, device=f"cuda:{index}")
        if view.byte_length != output.numel() * output.element_size():
            raise RuntimeError("IREE pooled result has an incompatible byte length")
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

    return tuple(replace(result) for result in converted)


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
    live-outs. The first call on a CUDA device loads and caches its VM context.
    Scalar-only segments require ``device`` to name a CUDA index. IREE's
    synchronous ABI and stream waits preclude CUDA graph capture.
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
