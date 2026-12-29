"""Launch IREE CUDA PTX exports directly on PyTorch's current stream."""

import ctypes
import threading
from pathlib import Path

from kashi.iree_dispatch import _create_kernel, _KernelManifest

_LOCK = threading.RLock()
_DRIVER = None
_MODULES = {}
_FUNCTIONS = {}


def _driver():
    """Initialize the CUDA driver using the process's existing CUDA context."""
    global _DRIVER
    with _LOCK:
        if _DRIVER is not None:
            return _DRIVER
        try:
            lib = ctypes.CDLL("libcuda.so.1")
        except OSError as exc:
            raise RuntimeError(
                "IREE direct CUDA execution requires libcuda.so.1"
            ) from exc
        signatures = {
            "cuInit": ([ctypes.c_uint], ctypes.c_int),
            "cuCtxGetCurrent": ([ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int),
            "cuModuleLoadData": (
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p],
                ctypes.c_int,
            ),
            "cuModuleGetFunction": (
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p],
                ctypes.c_int,
            ),
            "cuFuncSetAttribute": (
                [ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
                ctypes.c_int,
            ),
            "cuLaunchKernel": (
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
            "cuGetErrorString": (
                [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)],
                ctypes.c_int,
            ),
        }
        for name, (args, result) in signatures.items():
            func = getattr(lib, name)
            func.argtypes, func.restype = args, result
        _check(lib, "cuInit", lib.cuInit(0))
        _DRIVER = lib
        return lib


def _check(lib, name, status):
    """Turn a CUDA driver result into a diagnostic without hiding failures."""
    if status:
        message = ctypes.c_char_p()
        lib.cuGetErrorString(status, ctypes.byref(message))
        detail = (
            message.value.decode(errors="replace")
            if message.value
            else "unknown CUDA error"
        )
        raise RuntimeError(f"{name} failed ({status}): {detail}")


def _function_handle(lib, context, ptx, symbol, shared):
    """Cache module/function handles separately for each active CUDA context."""
    with _LOCK:
        key = (context, ptx)
        module = _MODULES.get(key)
        if module is None:
            module = ctypes.c_void_p()
            _check(
                lib,
                "cuModuleLoadData",
                lib.cuModuleLoadData(ctypes.byref(module), ptx),
            )
            _MODULES[key] = module
        fkey = (key, symbol)
        function = _FUNCTIONS.get(fkey)
        if function is None:
            function = ctypes.c_void_p()
            _check(
                lib,
                "cuModuleGetFunction",
                lib.cuModuleGetFunction(
                    ctypes.byref(function), module, symbol.encode()
                ),
            )
            _FUNCTIONS[fkey] = function
        if shared > 49152:
            # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8. This opts in
            # to dynamic shared memory above CUDA's default per-block limit.
            _check(
                lib, "cuFuncSetAttribute", lib.cuFuncSetAttribute(function, 8, shared)
            )
        return function


def create_cuda_kernel(
    executable: str,
    export: str,
    *,
    artifact_dir: Path,
    manifest: _KernelManifest | None = None,
):
    """Create a stable FX-compatible callable for one IREE CUDA PTX export.

    The returned callable accepts flow arguments plus workload, argument_dims,
    result_shapes, result_dtypes and tied_operands keyword metadata. It returns
    one tensor for a single result and a tuple for zero or multiple results.
    All tensors must be CUDA tensors on one device; unsupported layouts and ABI
    forms raise instead of silently changing the computation.
    """
    manifest = manifest or _KernelManifest(artifact_dir, "cuda")
    record = manifest.record(executable, export)
    return _create_kernel(
        record,
        manifest.grid(record),
        manifest.image(record),
        _launch_cuda,
    )


def _launch_cuda(ptx, symbol, shared, grid, block, stream, params, export):
    """Resolve a CUDA function in the current context and launch it."""
    lib = _driver()
    context = ctypes.c_void_p()
    _check(lib, "cuCtxGetCurrent", lib.cuCtxGetCurrent(ctypes.byref(context)))
    if not context.value:
        raise RuntimeError(f"IREE CUDA export {export}: no current CUDA context")
    function = _function_handle(lib, context.value, ptx, symbol, shared)
    _check(
        lib,
        "cuLaunchKernel",
        lib.cuLaunchKernel(
            function,
            *grid,
            *block,
            shared,
            ctypes.c_void_p(stream.cuda_stream),
            params,
            None,
        ),
    )
