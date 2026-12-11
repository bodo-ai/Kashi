"""Validate the native CPU launcher's diagnostics at the executable ABI boundary."""

import ctypes
import json

import pytest
import torch
from kashi import _native, iree_cpu


@pytest.fixture(scope="module")
def cpu_relu_artifacts(tmp_path_factory):
    directory = tmp_path_factory.mktemp("cpu-relu")
    _native.compile_iree(
        """module {
          func.func @main(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
            %y = torch.aten.relu %x : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
            return %y : !torch.vtensor<[4],f32>
          }
        }""",
        str(directory),
        target="llvm-cpu",
    )
    manifest = json.loads((directory / "kernel_manifest.json").read_text())
    ((executable, exports),) = manifest.items()
    ((export, record),) = exports.items()
    return directory, executable, export, record


def test_cpu_kernel_executes_linked_export(cpu_relu_artifacts):
    directory, executable, export, _ = cpu_relu_artifacts
    kernel = iree_cpu.create_cpu_kernel(executable, export, artifact_dir=directory)
    actual = kernel(
        torch.tensor([-3.0, 2.0, 0.0, -1.0]),
        workload=[],
        argument_dims=[],
        result_shapes=[[4]],
        result_dtypes=[torch.float32],
        tied_operands=[-1],
    )
    torch.testing.assert_close(actual, torch.tensor([0.0, 2.0, 0.0, 0.0]))


@pytest.mark.parametrize(
    ("fault", "error", "message"),
    [
        ("library", RuntimeError, r"Cannot load IREE CPU library .*absent-image"),
        ("symbol", RuntimeError, r"0 exports named absent_dispatch"),
        ("bindings", NotImplementedError, r"binding or constant count mismatch"),
    ],
)
def test_cpu_image_diagnoses_incompatible_link(
    cpu_relu_artifacts, fault, error, message
):
    directory, _, export, record = cpu_relu_artifacts
    path = directory / ("absent-image" if fault == "library" else record["file"])
    symbol = "absent_dispatch" if fault == "symbol" else record["entry"]
    with pytest.raises(error, match=message):
        iree_cpu._cpu_image(path, "", record["stable"], (), 0, 0, export, symbol)


@pytest.mark.parametrize(
    ("fault", "error", "message"),
    [
        ("no-abi", RuntimeError, r"does not provide ABI v0\.6"),
        ("features", NotImplementedError, r"library version/features/sanitizer"),
        (
            "imports",
            NotImplementedError,
            r"library imports or specialization constants",
        ),
        ("no-names", RuntimeError, r"incomplete export table"),
        ("null-dispatch", RuntimeError, r"has a null function pointer"),
        ("flags", NotImplementedError, r"CPU dispatch attributes"),
    ],
)
def test_cpu_kernel_rejects_malformed_library_query(
    cpu_relu_artifacts, monkeypatch, fault, error, message
):
    directory, executable, export, record = cpu_relu_artifacts
    path = str((directory / record["file"]).resolve())
    load = ctypes.CDLL
    library = load(path)
    native_query = library.iree_hal_executable_library_query
    native_query.argtypes = [ctypes.c_uint32, ctypes.POINTER(iree_cpu._Environment)]
    native_query.restype = ctypes.POINTER(iree_cpu._Library)

    def query(version, environment):
        # Change only what the external query reports, not the loaded image.
        if fault == "no-abi":
            return None
        table = iree_cpu._Library.from_buffer_copy(
            native_query(version, environment).contents
        )
        if fault == "features":
            header = iree_cpu._Header.from_buffer_copy(table.header.contents)
            header.features = 1
            table.header = ctypes.pointer(header)
        elif fault == "imports":
            table.imports.count = 1
        elif fault == "no-names":
            table.exports.names = None
        elif fault == "null-dispatch":
            table.exports.ptrs = (ctypes.c_void_p * table.exports.count)()
        elif fault == "flags":
            attrs = (iree_cpu._DispatchAttrs * table.exports.count)()
            ctypes.memmove(attrs, table.exports.attrs, ctypes.sizeof(attrs))
            for attr in attrs:
                attr.flags |= 4
            table.exports.attrs = attrs
        return ctypes.cast(
            ctypes.pointer(table), ctypes.POINTER(ctypes.POINTER(iree_cpu._Header))
        )

    monkeypatch.setattr(library, "iree_hal_executable_library_query", query)
    monkeypatch.setattr(
        ctypes, "CDLL", lambda filename: library if filename == path else load(filename)
    )
    with pytest.raises(error, match=message):
        iree_cpu.create_cpu_kernel(executable, export, artifact_dir=directory)


@pytest.mark.parametrize(
    ("grid", "block", "shared", "error", "message"),
    [
        pytest.param(
            (1, 1, 1),
            (0, 1, 1),
            0,
            NotImplementedError,
            r"workgroup dimensions",
            id="zero-block-dimension",
        ),
        pytest.param(
            (1, 1, 1),
            (2, 1, 1),
            0,
            NotImplementedError,
            r"workgroup size \(1, 1, 1\) != \(2, 1, 1\)",
            id="workgroup-mismatch",
        ),
        pytest.param(
            (1, 1, 1),
            (1, 1, 1),
            4097,
            NotImplementedError,
            r"local memory 4097 exceeds library allocation 4096",
            id="excess-scratch",
        ),
        pytest.param(
            (2, 3, 2),
            (1, 1, 1),
            4096,
            RuntimeError,
            r"status 7 at workgroup \(1, 2, 1\)",
            id="failed-dispatch",
        ),
    ],
)
def test_cpu_launch_reports_workgroup_errors(grid, block, shared, error, message):
    @iree_cpu._Dispatch
    def dispatch(_environment, _state, workgroup):
        workgroup = workgroup.contents
        coords = (
            workgroup.workgroup_id_x,
            workgroup.workgroup_id_y,
            workgroup.workgroup_id_z,
        )
        return 7 if coords == (1, 2, 1) else 0

    attrs = iree_cpu._DispatchAttrs(
        local_memory_pages=1, workgroup_size_x=1, workgroup_size_y=1, workgroup_size_z=1
    )
    image = (None, iree_cpu._Environment(), dispatch, attrs)
    with pytest.raises(error, match=rf"relu.*{message}"):
        iree_cpu._launch_cpu(image, "relu", shared, grid, block, (), (), "relu")
