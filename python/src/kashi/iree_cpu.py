"""Launch IREE LLVM-CPU executable exports synchronously on host tensors."""

import ctypes
from pathlib import Path

from kashi.iree_dispatch import _create_kernel, _KernelManifest


# These structures are the pinned IREE executable_library.h v0.6 ABI, not the
# LLVM implementation's internal dispatch function signature.
class _Header(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("name", ctypes.c_char_p),
        ("features", ctypes.c_uint32),
        ("sanitizer", ctypes.c_int),
    ]


class _Environment(ctypes.Structure):
    _fields_ = [
        ("constants", ctypes.POINTER(ctypes.c_uint32)),
        ("import_thunk", ctypes.c_void_p),
        ("import_funcs", ctypes.c_void_p),
        ("import_contexts", ctypes.c_void_p),
        ("processor", ctypes.c_uint64 * 8),
    ]


class _DispatchState(ctypes.Structure):
    _fields_ = [
        ("workgroup_size_x", ctypes.c_uint32),
        ("workgroup_size_y", ctypes.c_uint32),
        ("workgroup_size_z", ctypes.c_uint16),
        ("constant_count", ctypes.c_uint16),
        ("workgroup_count_x", ctypes.c_uint32),
        ("workgroup_count_y", ctypes.c_uint32),
        ("workgroup_count_z", ctypes.c_uint16),
        ("max_concurrency", ctypes.c_uint8),
        ("binding_count", ctypes.c_uint8),
        ("constants", ctypes.POINTER(ctypes.c_uint32)),
        ("binding_ptrs", ctypes.POINTER(ctypes.c_void_p)),
        ("binding_lengths", ctypes.POINTER(ctypes.c_size_t)),
    ]


class _WorkgroupState(ctypes.Structure):
    _fields_ = [
        ("workgroup_id_x", ctypes.c_uint32),
        ("workgroup_id_y", ctypes.c_uint32),
        ("workgroup_id_z", ctypes.c_uint16),
        ("reserved", ctypes.c_uint16),
        ("processor_id", ctypes.c_uint32),
        ("local_memory", ctypes.c_void_p),
        ("local_memory_size", ctypes.c_uint32),
    ]


class _DispatchAttrs(ctypes.Structure):
    _fields_ = [
        ("flags", ctypes.c_uint64),
        ("local_memory_pages", ctypes.c_uint16),
        ("constant_count", ctypes.c_uint8),
        ("binding_count", ctypes.c_uint8),
        ("workgroup_size_x", ctypes.c_uint32),
        ("workgroup_size_y", ctypes.c_uint32),
        ("workgroup_size_z", ctypes.c_uint16),
        ("parameter_count", ctypes.c_uint16),
        ("reserved", ctypes.c_uint64 * 5),
    ]


class _Imports(ctypes.Structure):
    _fields_ = [("count", ctypes.c_uint32), ("symbols", ctypes.c_void_p)]


class _Exports(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_uint32),
        ("ptrs", ctypes.POINTER(ctypes.c_void_p)),
        ("attrs", ctypes.POINTER(_DispatchAttrs)),
        ("params", ctypes.c_void_p),
        ("occupancy", ctypes.c_void_p),
        ("names", ctypes.POINTER(ctypes.c_char_p)),
        ("tags", ctypes.c_void_p),
        ("parameter_names", ctypes.c_void_p),
        ("source_locations", ctypes.c_void_p),
        ("stage_locations", ctypes.c_void_p),
    ]


class _Library(ctypes.Structure):
    _fields_ = [
        ("header", ctypes.POINTER(_Header)),
        ("imports", _Imports),
        ("exports", _Exports),
        ("constant_count", ctypes.c_uint32),
        # The source table follows; it is not needed for execution.
    ]


_Dispatch = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.POINTER(_Environment),
    ctypes.POINTER(_DispatchState),
    ctypes.POINTER(_WorkgroupState),
)


IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT = 64
IREE_HAL_EXECUTABLE_MAX_CONSTANT_COUNT = 64
IREE_PAGE_SIZE = 4096
IREE_PAGE_SIZE_SUB_1 = IREE_PAGE_SIZE - 1


def _unsupported(export, what):
    raise NotImplementedError(f"IREE CPU export {export}: unsupported {what}")


def _cpu_image(path, symbol, binding_count, constant_count, export):
    """Resolve an export through the library query, checking the public ABI."""
    # Dispatch pointers and export attributes below point into the loaded
    # image, so the CDLL is returned with them. ctypes never dlcloses, so the
    # code stays mapped even after the artifact directory is deleted.
    try:
        library = ctypes.CDLL(str(path.resolve()))
        query = library.iree_hal_executable_library_query
    except (OSError, AttributeError) as error:
        raise RuntimeError(
            f"Cannot load IREE CPU library {path} for {export}: {error}"
        ) from error
    query.argtypes = [ctypes.c_uint32, ctypes.POINTER(_Environment)]
    query.restype = ctypes.POINTER(ctypes.POINTER(_Header))
    # Pass an all-zero environment: no imports, specialization constants, or
    # CPU-feature data. The header documents zeroed processor data as the
    # "unavailable" value, and imports/constants are rejected below. 6 is
    # IREE_HAL_EXECUTABLE_LIBRARY_VERSION_0_6; the query returns NULL for a
    # library that needs a newer ABI.
    environment = _Environment()
    result = query(6, ctypes.byref(environment))
    if not result or not result[0]:
        raise RuntimeError(
            f"IREE CPU library {path} for {export} does not provide ABI v0.6"
        )
    header = result[0].contents
    if header.version != 6 or header.features or header.sanitizer:
        _unsupported(
            export,
            f"CPU library version/features/sanitizer {header.version}/{header.features}/{header.sanitizer}",
        )
    # The query returns the address of the `header` member, which is the first
    # member of iree_hal_executable_library_v0_t, so the same pointer also
    # addresses the imports and exports tables that follow it.
    table = ctypes.cast(result, ctypes.POINTER(_Library)).contents
    if table.imports.count or table.constant_count:
        _unsupported(export, "CPU library imports or specialization constants")
    exports = table.exports
    if not exports.count or not exports.ptrs or not exports.attrs or not exports.names:
        raise RuntimeError(
            f"IREE CPU library {path} for {export} has an incomplete export table"
        )
    name = symbol.encode()
    matches = [i for i in range(exports.count) if exports.names[i] == name]
    if len(matches) != 1:
        raise RuntimeError(
            f"IREE CPU library {path} for {export} has {len(matches)} exports named {symbol}"
        )
    ordinal = matches[0]
    attrs = exports.attrs[ordinal]
    if not exports.ptrs[ordinal]:
        raise RuntimeError(f"IREE CPU export {export} has a null function pointer")
    if attrs.constant_count != constant_count or attrs.binding_count != binding_count:
        _unsupported(export, "CPU library binding or constant count mismatch")
    # IREE_HAL_EXECUTABLE_MAX_{BINDING,CONSTANT}_COUNT are both 64. Flag bits
    # 0 (SEQUENTIAL) and 1 (WORKGROUP_SIZE_DYNAMIC) are scheduling hints that
    # this serial launcher satisfies by always running the declared static
    # workgroup size; any other flag or a nonzero reserved word is unknown.
    if (
        binding_count > IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT
        or constant_count > IREE_HAL_EXECUTABLE_MAX_CONSTANT_COUNT
        or attrs.flags & ~3
        or any(attrs.reserved)
    ):
        _unsupported(export, "CPU dispatch attributes")
    # Keep CDLL and environment alive as long as the returned kernel exists;
    # the dispatch pointer and export attributes belong to the loaded library.
    return library, environment, _Dispatch(exports.ptrs[ordinal]), attrs


def _launch_cpu(image, symbol, shared, grid, block, bindings, constants, export):
    """Invoke every workgroup inline; arrays and scratch remain live until return."""
    _library, environment, dispatch, attrs = image
    # The dispatch state stores workgroup counts and sizes as u32 for x/y but
    # only u16 for z; reject launches that would silently truncate.
    if (
        grid[2] > 0xFFFF
        or block[0] > 0xFFFFFFFF
        or block[1] > 0xFFFFFFFF
        or block[2] > 0xFFFF
        or any(x <= 0 for x in block)
    ):
        _unsupported(export, f"CPU workgroup dimensions {grid}, {block}")
    # A zero attribute means the compiler left that dimension unspecified, so
    # the launcher's size is used; a nonzero one must match exactly.
    declared = (attrs.workgroup_size_x, attrs.workgroup_size_y, attrs.workgroup_size_z)
    if any(size and size != actual for size, actual in zip(declared, block)):
        _unsupported(export, f"CPU library workgroup size {declared} != {block}")
    local_size = attrs.local_memory_pages * IREE_PAGE_SIZE
    if shared > local_size:
        _unsupported(
            export, f"CPU local memory {shared} exceeds library allocation {local_size}"
        )
    constant_array = (ctypes.c_uint32 * len(constants))(*constants)
    pointers = (ctypes.c_void_p * len(bindings))(
        *(tensor.data_ptr() for tensor in bindings)
    )
    lengths = (ctypes.c_size_t * len(bindings))(
        *(tensor.numel() * tensor.element_size() for tensor in bindings)
    )
    # Positional order follows _DispatchState._fields_: workgroup size (x, y,
    # z), constant count, workgroup count (x, y, z), max_concurrency (1:
    # workgroups run serially), binding count, then the constant, pointer, and
    # length arrays.
    state = _DispatchState(
        *block,
        len(constants),
        *grid,
        1,
        len(bindings),
        constant_array,
        pointers,
        lengths,
    )
    # IREE specifies 4096-byte pages; align the transient per-workgroup storage
    # to a page as well and reuse it only after the preceding workgroup returns.
    scratch = (
        ctypes.create_string_buffer(local_size + IREE_PAGE_SIZE_SUB_1)
        if local_size
        else None
    )
    scratch_ptr = (
        (ctypes.addressof(scratch) + IREE_PAGE_SIZE_SUB_1) & ~IREE_PAGE_SIZE_SUB_1
        if scratch is not None
        else None
    )
    workgroup = _WorkgroupState(local_memory=scratch_ptr, local_memory_size=local_size)
    # Run every workgroup serially on the calling thread, reusing one
    # workgroup-state struct and updating only its ids.
    for z in range(grid[2]):
        workgroup.workgroup_id_z = z
        for y in range(grid[1]):
            workgroup.workgroup_id_y = y
            for x in range(grid[0]):
                workgroup.workgroup_id_x = x
                status = dispatch(
                    ctypes.byref(environment),
                    ctypes.byref(state),
                    ctypes.byref(workgroup),
                )
                if status:
                    raise RuntimeError(
                        f"IREE CPU export {export} failed with status {status} at workgroup {(x, y, z)}"
                    )


def create_cpu_kernel(
    executable: str,
    export: str,
    *,
    artifact_dir: Path,
    manifest: _KernelManifest | None = None,
):
    """Create an FX-compatible direct CPU callable for an IREE Flow export."""
    manifest = manifest or _KernelManifest(artifact_dir, "cpu")
    record = manifest.record(executable, export)
    grid = manifest.grid(record)
    image = _cpu_image(
        manifest.directory / record.file,
        record.entry,
        len(record.binding_alignments),
        record.constant_count,
        record.qualified,
    )
    return _create_kernel(record, grid, image, _launch_cpu)
