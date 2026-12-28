"""Shared metadata and dispatch setup for IREE's direct kernel launchers."""

import contextlib
import ctypes
import json
import operator
from dataclasses import dataclass
from math import prod
from pathlib import Path

import torch

from kashi import _native

_FLOW_DTYPES = {
    "f64": (torch.float64,),
    "f32": (torch.float32,),
    "f16": (torch.float16,),
    "bf16": (torch.bfloat16,),
    "i1": (torch.bool,),
    "i8": (torch.int8, torch.uint8),
    "ui8": (torch.uint8,),
    "i16": (torch.int16, torch.uint16),
    "ui16": (torch.uint16,),
    "i32": (torch.int32, torch.uint32),
    "ui32": (torch.uint32,),
    "i64": (torch.int64, torch.uint64),
    "ui64": (torch.uint64,),
}
_SCALAR_WORDS = {"i32": 1, "f32": 1, "i64": 2, "index": 2}
_UINT32_MAX = (1 << 32) - 1
_INT64_MAX = (1 << 63) - 1
_XYZ = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class _Tensor:
    access: str
    shape: tuple[int | None, ...]
    element: str


@dataclass(frozen=True, slots=True)
class _Scalar:
    scalar: str


@dataclass(frozen=True, slots=True)
class _DynamicGrid:
    file: str
    entry: str
    workload_count: int


@dataclass(frozen=True, slots=True)
class _Export:
    backend: str
    executable: str
    export: str
    stable: str
    file: str
    entry: str
    arguments: tuple[_Tensor | _Scalar, ...]
    binding_alignments: tuple[int, ...]
    workgroup_size: _XYZ
    local_memory_bytes: int
    grid: _XYZ | _DynamicGrid

    @property
    def constant_count(self):
        return _constant_words(self.arguments)

    @property
    def qualified(self):
        return f"{self.executable}::{self.export}"

    @property
    def label(self):
        return f"IREE {self.backend.upper()} export {self.qualified}"

    @classmethod
    def from_manifest(cls, raw, backend, executable, export):
        """Validate and convert a kernel manifest into a typed Export"""
        reader = _ManifestReader(
            f"IREE {backend.upper()} export {executable}::{export}"
        )
        if not isinstance(raw, dict):
            _invalid(reader.label, "record")
        stable = reader.text(raw, "stable")
        file = reader.text(raw, "file")
        entry = reader.text(raw, "entry")
        arguments, bindings = reader.arguments(raw.get("arguments"))
        alignments = reader.binding_alignments(raw.get("binding_alignments"), bindings)
        count = reader.integer(raw.get("constant_count"), "constant_count")
        if count != _constant_words(arguments):
            _invalid(reader.label, "constant_count for scalar arguments")
        return cls(
            backend=backend,
            executable=executable,
            export=export,
            stable=stable,
            file=file,
            entry=entry,
            arguments=arguments,
            binding_alignments=alignments,
            workgroup_size=reader.xyz(raw.get("workgroup_size"), "workgroup_size", 1),
            local_memory_bytes=reader.local_memory(
                raw.get("local_memory_bytes"), backend
            ),
            grid=reader.grid(raw.get("grid")),
        )


def _constant_words(arguments):
    return sum(
        _SCALAR_WORDS[arg.scalar] for arg in arguments if isinstance(arg, _Scalar)
    )


@dataclass(frozen=True, slots=True)
class _ManifestReader:
    label: str

    def text(self, obj, field, prefix=""):
        value = obj.get(field)
        if not isinstance(value, str) or not value or "\0" in value:
            _invalid(self.label, prefix + field)
        if field == "file" and (Path(value).name != value or value == ".."):
            _invalid(self.label, prefix + field)
        return value

    def integer(self, value, field, minimum=0, maximum=_UINT32_MAX):
        if type(value) is not int or not minimum <= value <= maximum:
            _invalid(self.label, field)
        return value

    def array(self, value, field):
        if not isinstance(value, list):
            _invalid(self.label, field)
        return value

    def xyz(self, value, field, minimum):
        if len(self.array(value, field)) != 3:
            _invalid(self.label, field)
        return tuple(self.integer(dim, field, minimum) for dim in value)

    def arguments(self, value):
        arguments = []
        bindings = 0
        for i, arg in enumerate(self.array(value, "arguments")):
            field = f"arguments[{i}]"
            if not isinstance(arg, dict):
                _invalid(self.label, field)
            if "scalar" in arg:
                kind = self.text(arg, "scalar", field + ".")
                if len(arg) != 1 or kind not in _SCALAR_WORDS:
                    _invalid(self.label, field + ".scalar")
                arguments.append(_Scalar(kind))
            else:
                access = arg.get("access")
                if access not in ("readonly", "writeonly", "readwrite"):
                    _invalid(self.label, field + ".access")
                element = self.text(arg, "element", field + ".")
                if element not in _FLOW_DTYPES:
                    _invalid(self.label, field + ".element")
                shape = self.array(arg.get("shape"), field + ".shape")
                for dim in shape:
                    if dim is not None:
                        self.integer(dim, field + ".shape", maximum=_INT64_MAX)
                arguments.append(_Tensor(access, tuple(shape), element))
                bindings += 1
        return tuple(arguments), bindings

    def binding_alignments(self, value, bindings):
        aligns = self.array(value, "binding_alignments")
        if len(aligns) != bindings:
            _invalid(self.label, "binding_alignments")
        for alignment in aligns:
            self.integer(alignment, "binding_alignments", 1, (1 << 64) - 1)
            if alignment & (alignment - 1):
                _invalid(self.label, "binding_alignments")
        return tuple(aligns)

    def local_memory(self, value, backend):
        return self.integer(
            value,
            "local_memory_bytes",
            maximum=(1 << 31) - 1 if backend == "cuda" else _UINT32_MAX,
        )

    def grid(self, grid):
        if isinstance(grid, dict):
            if grid.get("file") != "grid.bc":
                _invalid(self.label, "grid.file")
            return _DynamicGrid(
                grid["file"],
                self.text(grid, "entry", "grid."),
                self.integer(grid.get("workload_count"), "grid.workload_count"),
            )
        return self.xyz(grid, "grid", 0)


def _invalid(label, field):
    raise RuntimeError(f"{label}: invalid {field} in kernel manifest; recompile")


class _KernelManifest:
    def __init__(self, directory, backend):
        self.directory = Path(directory)
        self.backend = backend
        self._records = None
        self._grid_module = None
        self._functions = {}
        self._images = {}

    def record(self, executable, export):
        label = f"IREE {self.backend.upper()} export {executable}::{export}"
        if self._records is None:
            try:
                self._records = json.loads(
                    (self.directory / "kernel_manifest.json").read_text()
                )
            except (OSError, ValueError) as error:
                raise RuntimeError(
                    f"{label}: cannot read kernel_manifest.json; recompile: {error}"
                ) from error
        try:
            exports = self._records[executable]
            record = exports[export]
        except (KeyError, TypeError):
            _invalid(label, "record")
        if not isinstance(record, _Export):
            exports[export] = record = _Export.from_manifest(
                record, self.backend, executable, export
            )
        return record

    def image(self, record):
        if record.file not in self._images:
            try:
                self._images[record.file] = (self.directory / record.file).read_bytes()
            except OSError as error:
                raise RuntimeError(
                    f"{record.label}: cannot read {record.file}: {error}"
                ) from error
        return self._images[record.file]

    def grid(self, record):
        grid = record.grid
        if isinstance(grid, tuple):
            return lambda workload: grid
        if grid.entry not in self._functions:
            try:
                if self._grid_module is None:
                    self._grid_module = _native._GridModule(self.directory / grid.file)
                address = self._grid_module.lookup(grid.entry)
            except RuntimeError as error:
                raise RuntimeError(
                    f"{record.label}: cannot load grid {grid.file} entry {grid.entry}: {error}"
                ) from error
            self._functions[grid.entry] = _GridABI(address)
        return _GridFunction(
            self._grid_module,
            self._functions[grid.entry],
            grid.workload_count,
            record.label,
        )


_GridABI = ctypes.CFUNCTYPE(
    None, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)
)


class _GridFunction:
    def __init__(self, grid_module, function, workload_count, label):
        self.grid_module = grid_module
        self.function = function
        self.workload_count = workload_count
        self.label = label
        self.input_type = ctypes.c_int64 * workload_count

    def __call__(self, workload):
        if len(workload) != self.workload_count:
            raise ValueError(
                f"{self.label}: workload count {len(workload)} != {self.workload_count}"
            )
        inputs = self.input_type()
        for index, value in enumerate(workload):
            try:
                value = operator.index(value)
            except TypeError as error:
                raise ValueError(
                    f"{self.label}: workload[{index}] must be a signed 64-bit integer"
                ) from error
            if not -(1 << 63) <= value <= _INT64_MAX:
                raise ValueError(
                    f"{self.label}: workload[{index}] outside signed 64-bit range"
                )
            inputs[index] = value
        xyz = (ctypes.c_int64 * 3)()
        self.function(inputs, xyz)
        if any(dim < 0 or dim > _UINT32_MAX for dim in xyz):
            raise ValueError(f"{self.label}: invalid grid {tuple(xyz)}")
        return tuple(xyz)


def _unsupported(label, what):
    raise NotImplementedError(f"{label}: unsupported {what}")


def _dimensions(dims, label):
    try:
        return tuple(operator.index(dim) for dim in dims)
    except TypeError as error:
        raise ValueError(f"{label}: expected integer tensor dimensions") from error


def _validate_tensor(shape, dtype, specification, label, dynamic=None):
    if dtype not in _FLOW_DTYPES[specification.element] or len(shape) != len(
        specification.shape
    ):
        raise ValueError(f"{label}: tensor does not match {specification}")
    for expected, actual in zip(specification.shape, shape):
        if expected is None:
            if dynamic is not None:
                dynamic.append(actual)
        elif expected != actual:
            raise ValueError(f"{label}: tensor does not match {specification}")


def _pack_scalar(value, kind, label):
    if kind == "f32":
        try:
            return (ctypes.c_uint32.from_buffer_copy(ctypes.c_float(value)).value,)
        except (TypeError, OverflowError):
            _unsupported(label, f"{kind} scalar {type(value).__name__}")
    try:
        number = operator.index(value)
    except TypeError:
        _unsupported(label, f"{kind} scalar {type(value).__name__}")
    bits = 32 * _SCALAR_WORDS[kind]
    if number < -(1 << (bits - 1)) or number >= (1 << bits):
        _unsupported(label, f"{kind} scalar outside {bits}-bit range")
    number &= (1 << bits) - 1
    return (number & _UINT32_MAX, number >> 32) if bits == 64 else (number,)


def _empty_aligned(shape, dtype, device, alignment):
    """Allocate a dense result whose starting address can meet byte alignment.

    ``shape`` counts elements along each axis; ``alignment`` is a positive
    power of two in BYTES from validated binding metadata. For requests above
    64 bytes, reserve padding in elements (converting with ``dtype.itemsize``)
    and select an aligned subview without copying data. Smaller requests use
    the ordinary allocator; the caller checks every actual pointer before a
    nonempty launch. Empty results need no usable launch address.
    """
    if alignment <= 64 or not (count := prod(shape)):
        return torch.empty(shape, dtype=dtype, device=device)
    itemsize = dtype.itemsize
    storage = torch.empty(count + alignment // itemsize - 1, dtype=dtype, device=device)
    start = (-storage.data_ptr() % alignment) // itemsize
    return storage.narrow(0, start, count).view(shape)


def _create_kernel(record, evaluate_grid, image, launch):
    backend = record.backend
    cpu = backend == "cpu"
    label = record.label
    qualified = record.qualified
    arguments = record.arguments
    aligns = record.binding_alignments

    def kernel(
        *args,
        workload,
        argument_dims,
        result_shapes,
        result_dtypes,
        tied_operands,
        result_device=None,
    ):
        """Allocate outputs and dispatch on the input or explicit result device.

        Result shapes and argument_dims count tensor elements, whereas binding
        alignments and shared-memory size count bytes. ``workload`` feeds the
        group-count region; it is not itself the final launch grid. A tied
        result reuses args[tied] instead of allocating independent storage.
        ``result_device`` supplies the device when no input tensor exists.
        """
        # Dynamic shape operands are metadata, not extra kernel constants.
        if len(result_shapes) != len(result_dtypes) or len(result_shapes) != len(
            tied_operands
        ):
            raise ValueError(f"{label}: inconsistent result metadata")
        if len(arguments) < len(args):
            _unsupported(label, "flow argument count")
        bindings, dynamic_dims = [], []
        constants = []
        device = None
        for arg, specification in zip(args, arguments):
            if isinstance(specification, _Scalar):
                if isinstance(arg, torch.Tensor):
                    _unsupported(label, f"{specification.scalar} scalar tensor")
                constants.extend(_pack_scalar(arg, specification.scalar, label))
                continue
            if not isinstance(arg, torch.Tensor):
                _unsupported(label, f"non-tensor binding {specification}")
            if device is None:
                device = arg.device
            elif arg.device != device:
                _unsupported(label, "mixed input devices")
            if not arg.is_contiguous():
                _unsupported(label, "non-contiguous tensor binding")
            _validate_tensor(arg.shape, arg.dtype, specification, label, dynamic_dims)
            bindings.append(arg)
        if device is None:
            device = torch.device(result_device or ("cpu" if cpu else "cuda"))
        if device.type != ("cpu" if cpu else "cuda"):
            _unsupported(label, f"missing {backend.upper()} tensor device")
        if _dimensions(argument_dims, label) != tuple(dynamic_dims):
            raise ValueError(f"{label}: argument dimensions do not match tensors")
        outputs = []
        output_index = len(args)
        with contextlib.nullcontext() if cpu else torch.cuda.device(device):
            for shape, dtype, tied in zip(result_shapes, result_dtypes, tied_operands):
                shape = _dimensions(shape, label)
                if any(dim < 0 for dim in shape):
                    raise ValueError(f"{label}: negative output shape {shape}")
                if type(tied) is not int or tied < -1 or tied >= len(args):
                    _unsupported(label, f"tied operand {tied}")
                if tied == -1:
                    if output_index >= len(arguments) or not isinstance(
                        arguments[output_index], _Tensor
                    ):
                        _unsupported(label, "flow result binding signature")
                    specification = arguments[output_index]
                    _validate_tensor(shape, dtype, specification, label)
                    out = _empty_aligned(shape, dtype, device, aligns[len(bindings)])
                    bindings.append(out)
                    output_index += 1
                else:
                    out = args[tied]
                    if not isinstance(out, torch.Tensor):
                        _unsupported(label, f"tied operand {tied}")
                    if out.dtype != dtype or tuple(out.shape) != shape:
                        _unsupported(
                            label, f"tied operand {tied} result shape or dtype"
                        )
                outputs.append(out)
            if output_index != len(arguments):
                _unsupported(label, "flow result binding signature")
            grid = evaluate_grid(workload)
            if all(grid):
                # data_ptr() names the logical first element, including any
                # view offset. Check this address, not the allocation's base:
                # contiguous storage need not start on the required byte boundary.
                for tensor, alignment in zip(bindings, aligns):
                    if not tensor.data_ptr():
                        _unsupported(label, "null tensor binding in nonempty launch")
                    if tensor.data_ptr() % alignment:
                        _unsupported(label, f"binding alignment {alignment}")
                if cpu:
                    launch(
                        image,
                        record.entry,
                        record.local_memory_bytes,
                        grid,
                        record.workgroup_size,
                        bindings,
                        constants,
                        qualified,
                    )
                else:
                    stream = torch.cuda.current_stream(device)
                    for tensor in bindings:
                        tensor.record_stream(stream)
                    values = [ctypes.c_uint64(t.data_ptr()) for t in bindings]
                    values.extend(ctypes.c_uint32(c) for c in constants)
                    params = (ctypes.c_void_p * len(values))(
                        *(ctypes.addressof(value) for value in values)
                    )
                    try:
                        launch(
                            image,
                            record.entry,
                            record.local_memory_bytes,
                            grid,
                            record.workgroup_size,
                            stream,
                            params,
                            qualified,
                        )
                    except RuntimeError as error:
                        raise RuntimeError(f"{label}: {error}") from error
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    name = f"iree_{backend}_{record.executable}_{record.export}"
    kernel.__name__ = "".join(c if c.isalnum() else "_" for c in name)
    kernel.__module__ = launch.__module__
    kernel.binding_alignments = aligns
    return kernel
