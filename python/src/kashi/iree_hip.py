"""Launch IREE ROCm HSACO exports directly on PyTorch's current HIP stream."""

import ctypes
import sys
from pathlib import Path

import torch

from kashi.iree_dispatch import _create_kernel, _KernelManifest

_DRIVER = None
_MODULES = {}
_FUNCTIONS = {}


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
    key = (context, image)
    module = _MODULES.get(key)
    if module is None:
        module = ctypes.c_void_p()
        _check(
            lib,
            "hipModuleLoadData",
            lib.hipModuleLoadData(ctypes.byref(module), image),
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


def create_hip_kernel(
    executable: str,
    export: str,
    *,
    artifact_dir: Path,
    manifest: _KernelManifest | None = None,
):
    """Create an FX-compatible direct HIP callable for an IREE Flow export."""
    manifest = manifest or _KernelManifest(artifact_dir, "hip")
    record = manifest.record(executable, export)
    return _create_kernel(
        record,
        manifest.grid(record),
        manifest.image(record),
        _launch_hip,
    )
