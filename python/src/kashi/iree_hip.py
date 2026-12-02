"""Launch IREE ROCm HSACO exports directly on PyTorch's current HIP stream."""

import ctypes
import re
import struct
import sys
import threading
from pathlib import Path

import torch

from kashi.iree_cuda import _balanced, _create_kernel, _metadata, _split, _unsupported

_LOCK = threading.RLock()
_DRIVER = None
_MODULES = {}
_FUNCTIONS = {}


def _hsaco_symbols(image, symbol):
    """Check the linked name in the dynamic symbols of an AMDGPU ELF image."""

    def invalid():
        raise ValueError("Invalid or unsupported HSACO ELF image")

    if len(image) < 64 or image[:7] != b"\x7fELF\x02\x01\x01":
        invalid()
    try:
        kind, machine = struct.unpack_from("<HH", image, 16)
        section_offset = struct.unpack_from("<Q", image, 40)[0]
        section_size, section_count = struct.unpack_from("<HH", image, 58)
        if (kind, machine) != (3, 224) or section_size < 64 or not section_count:
            invalid()
        if (
            section_offset > len(image)
            or section_count > (len(image) - section_offset) // section_size
        ):
            invalid()

        def section(index):
            if index >= section_count:
                invalid()
            return struct.unpack_from(
                "<IIQQQQIIQQ", image, section_offset + index * section_size
            )

        def contents(offset, size):
            if offset > len(image) or size > len(image) - offset:
                invalid()
            return image[offset : offset + size]

        wanted = symbol.encode("utf-8")
        if not wanted or b"\0" in wanted:
            invalid()
        for index in range(section_count):
            _, section_type, _, _, offset, size, link, _, _, entry_size = section(index)
            if section_type != 11:  # SHT_DYNSYM: what the HIP loader can resolve.
                continue
            if entry_size < 24 or size % entry_size:
                invalid()
            symbols = contents(offset, size)
            strings_section = section(link)
            if strings_section[1] != 3:  # SHT_STRTAB
                invalid()
            strings = contents(strings_section[4], strings_section[5])
            for pos in range(0, len(symbols), entry_size):
                name_offset, info, visibility, section_index, _, _ = struct.unpack_from(
                    "<IBBHQQ", symbols, pos
                )
                if name_offset >= len(strings):
                    invalid()
                end = strings.find(b"\0", name_offset)
                if end < 0:
                    invalid()
                name = strings[name_offset:end]
                # ROCm may expose the function itself or its kernel descriptor.
                is_kernel = (name == wanted and (info & 15) == 2) or (
                    name == wanted + b".kd" and (info & 15) == 1
                )
                if (
                    is_kernel
                    and info >> 4 in (1, 2)
                    and 0 < section_index < section_count
                    and visibility & 3 not in (1, 2)
                ):
                    return
    except (struct.error, OverflowError):
        invalid()
    raise RuntimeError(f"Missing HSACO kernel symbol {symbol}")


def _alignment(attributes, name, export):
    """Read an optional power-of-two alignment without ignoring malformed values."""
    matches = [attr for attr in _split(attributes) if re.match(rf"{name}\b", attr)]
    if not matches:
        return 1
    if len(matches) != 1:
        _unsupported(export, f"duplicate {name} attributes")
    match = re.fullmatch(
        rf"{name}\s*=\s*(\d+)\s*:\s*i(?:32|64)|{name}\s*=\s*(\d+)\s*:\s*index",
        matches[0],
    )
    if not match:
        _unsupported(export, f"{name} attribute {matches[0]}")
    alignment = int(next(value for value in match.groups() if value is not None))
    if not alignment or alignment & (alignment - 1):
        _unsupported(export, f"{name} alignment {alignment}")
    return alignment


def _hip_image(
    path, target, stable, stream_args, binding_count, constant_count, export, symbol
):
    """Validate IREE's ROCDL kernel signature and its linked HSACO image."""
    pattern = rf"\bllvm\.func\s+@{re.escape(stable)}\s*\("
    functions = list(re.finditer(pattern, target))
    if len(functions) != 1:
        _unsupported(export, f"ROCDL function for stable export {stable}")
    args, end = _balanced(target, functions[0].end() - 1, "(", ")")
    args = _split(args)
    if len(args) != binding_count + constant_count:
        _unsupported(export, "ROCDL parameter count")
    attrs = re.match(r"\s*attributes\s*\{", target[end:])
    if not attrs:
        _unsupported(export, "ROCDL kernel function attributes or return type")
    function_attrs, _ = _balanced(target, end + attrs.end() - 1, "{", "}")
    if "rocdl.kernel" not in _split(function_attrs):
        _unsupported(export, "ROCDL function is not a kernel")

    aligns = []
    allowed = {
        "llvm.inreg",
        "llvm.noalias",
        "llvm.nonnull",
        "llvm.noundef",
        "llvm.readonly",
        "llvm.writeonly",
        "llvm.nocapture",
    }
    for index, arg in enumerate(args):
        match = re.fullmatch(
            r"%[\w.$-]+\s*:\s*(!llvm\.ptr<1>|i32)(?:\s*\{(.*)\})?\s*",
            arg,
            re.DOTALL,
        )
        expected = "!llvm.ptr<1>" if index < binding_count else "i32"
        if not match or match.group(1) != expected:
            _unsupported(export, f"ROCDL pointer or constant parameter type {arg}")
        attributes = match.group(2) or ""
        for attr in _split(attributes):
            if attr not in allowed and not re.match(r"llvm\.align\b", attr):
                _unsupported(export, f"ROCDL parameter attribute {attr}")
        alignment = _alignment(attributes, r"llvm\.align", export)
        if index < binding_count:
            # Stream alignment can be stronger than LLVM's parameter attribute;
            # lowered instructions may assume the former inside the kernel body.
            stream_attr = re.search(r"\{([^{}]*)\}", stream_args[index])
            stream_align = _alignment(
                stream_attr.group(1) if stream_attr else "",
                r"stream\.alignment",
                export,
            )
            aligns.append(max(alignment, stream_align))
        elif re.search(r"\bllvm\.align\b", attributes):
            _unsupported(export, "ROCDL constant alignment")

    image = path.read_bytes()
    _hsaco_symbols(image, symbol)
    return image, aligns


def _hip_library():
    """Load the HIP ABI version used by PyTorch, not an unrelated system HIP."""
    version = torch.version.hip
    if not version:
        raise RuntimeError("IREE HIP execution requires a ROCm PyTorch build")
    name = (
        "amdhip64.dll"
        if sys.platform == "win32"
        else f"libamdhip64.so.{version.split('.', 1)[0]}"
    )
    try:
        return ctypes.CDLL(name)
    except OSError as exc:
        raise RuntimeError(f"IREE HIP execution requires {name}") from exc


def _driver():
    """Load HIP lazily and initialize it in PyTorch's existing process."""
    global _DRIVER
    with _LOCK:
        if _DRIVER is not None:
            return _DRIVER
        # A system HIP from a different release cannot safely consume PyTorch
        # streams or pointers, even if its unversioned soname happens to load.
        lib = _hip_library()
        signatures = {
            "hipInit": ([ctypes.c_uint], ctypes.c_int),
            "hipCtxGetCurrent": ([ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int),
            "hipModuleLoadData": (
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p],
                ctypes.c_int,
            ),
            "hipModuleGetFunction": (
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p],
                ctypes.c_int,
            ),
            "hipModuleLaunchKernel": (
                [
                    ctypes.c_void_p,
                    ctypes.c_uint,
                    ctypes.c_uint,
                    ctypes.c_uint,
                    ctypes.c_uint,
                    ctypes.c_uint,
                    ctypes.c_uint,
                    ctypes.c_uint,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.c_void_p,
                ],
                ctypes.c_int,
            ),
            "hipGetErrorString": ([ctypes.c_int], ctypes.c_char_p),
        }
        try:
            for name, (args, result) in signatures.items():
                function = getattr(lib, name)
                function.argtypes, function.restype = args, result
        except AttributeError as exc:
            raise RuntimeError(f"IREE HIP driver is missing {name}") from exc
        _check(lib, "hipInit", lib.hipInit(0))
        _DRIVER = lib
        return lib


def _check(lib, name, status):
    """Propagate HIP API failures with the driver's original error text."""
    if status:
        message = lib.hipGetErrorString(status)
        detail = message.decode(errors="replace") if message else "unknown HIP error"
        raise RuntimeError(f"{name} failed ({status}): {detail}")


def _function_handle(lib, context, image, symbol):
    """Retain modules and functions for the lifetime of their HIP context."""
    with _LOCK:
        key = (context, image)
        module = _MODULES.get(key)
        if module is None:
            # The HSACO is binary and can contain NULs; pass the entire image.
            storage = ctypes.create_string_buffer(image)
            module = ctypes.c_void_p()
            _check(
                lib,
                "hipModuleLoadData",
                lib.hipModuleLoadData(ctypes.byref(module), storage),
            )
            _MODULES[key] = module
        fkey = (key, symbol)
        function = _FUNCTIONS.get(fkey)
        if function is None:
            function = ctypes.c_void_p()
            _check(
                lib,
                "hipModuleGetFunction",
                lib.hipModuleGetFunction(
                    ctypes.byref(function), module, symbol.encode("utf-8")
                ),
            )
            _FUNCTIONS[fkey] = function
        return function


def _launch_hip(image, symbol, shared, grid, block, stream, params, export):
    """Launch with the caller's PyTorch HIP stream, including during capture."""
    lib = _driver()
    context = ctypes.c_void_p()
    _check(lib, "hipCtxGetCurrent", lib.hipCtxGetCurrent(ctypes.byref(context)))
    if not context.value:
        raise RuntimeError(f"IREE HIP export {export}: no current HIP context")
    function = _function_handle(lib, context.value, image, symbol)
    _check(
        lib,
        "hipModuleLaunchKernel",
        lib.hipModuleLaunchKernel(
            function,
            *grid,
            *block,
            shared,
            ctypes.c_void_p(stream.cuda_stream),
            params,
            None,
        ),
    )


def create_hip_kernel(executable: str, export: str, *, artifact_dir: Path):
    """Create the direct HIP counterpart to :func:`create_cuda_kernel`."""
    metadata = _metadata(
        Path(artifact_dir), executable, export, image_loader=_hip_image
    )
    return _create_kernel(executable, export, metadata, _launch_hip, "hip", __name__)
