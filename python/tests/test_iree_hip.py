"""Direct HIP launch validates the IREE ABI and uses PyTorch's stream."""

import ctypes
import json
import re
import struct

import pytest
import torch
from kashi.iree_dispatch import _metadata
from kashi.iree_hip import _hip_image, create_hip_kernel


def _hsaco():
    """Build a minimal ELF64 AMDGPU dynamic symbol table for metadata tests."""
    # This synthetic ELF is not executable. Keeping its layout independent of
    # pyelftools also lets the tests corrupt specific headers and symbol fields.
    # ELF sections and symbols: https://gabi.xinuos.com/elf/03-sheader.html
    # AMDGPU code objects: https://llvm.org/docs/AMDGPUUsage.html#amdgpu-elf-code-object
    name = b"linked_entry"
    strings = b"\0" + name + b"\0" + name + b".kd\0"
    symbols = b"\0" * 24
    symbols += struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0, 1)
    symbols += struct.pack("<IBBHQQ", len(name) + 2, 0x11, 0, 1, 0, 64)
    header = bytearray(64)
    header[:16] = b"\x7fELF\x02\x01\x01\x40" + b"\0" * 8
    struct.pack_into(
        "<HHIQQQIHHHHHH", header, 16, 3, 224, 1, 0, 0, 64, 0, 64, 0, 0, 64, 3, 0
    )
    strings_offset = 64 + 3 * 64
    symbols_offset = strings_offset + len(strings)
    sections = b"\0" * 64
    sections += struct.pack(
        "<IIQQQQIIQQ", 0, 3, 0, 0, strings_offset, len(strings), 0, 0, 1, 0
    )
    sections += struct.pack(
        "<IIQQQQIIQQ", 0, 11, 0, 0, symbols_offset, len(symbols), 1, 1, 8, 24
    )
    return bytes(header) + sections + strings + symbols


def _artifacts(
    tmp_path, *, llvm_args=None, stream_args=None, image=None, entry="linked_entry"
):
    """Write independently named flow, target and linked-code export metadata."""
    if llvm_args is None:
        llvm_args = "%arg0: !llvm.ptr<1> {llvm.align = 16 : i32}, %arg1: i32"
    if stream_args is None:
        stream_args = (
            "%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: i32"
        )
    (tmp_path / "phases").mkdir()
    (tmp_path / "flow.mlir").write_text("""
flow.executable private @example {
  flow.executable.export public @flow_fn as("entry") workgroups() -> (index, index, index) {}
  builtin.module { func.func @flow_fn(%arg0: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<4xf32>>, %arg1: i32) { return } }
}
""")
    (tmp_path / "phases" / "x.stream.mlir").write_text(f"""
stream.executable private @example {{
  builtin.module {{ func.func @stable_name({stream_args}) {{ return }} }}
}}
""")
    (tmp_path / "phases" / "x.executable-targets.mlir").write_text(f"""
hal.executable private @example {{
  hal.executable.variant public @rocm_hsaco_fb target(#target) {{
    hal.executable.export public @stable_name ordinal(0) layout(#layout) count(%arg0: !hal.device) -> (index, index, index) {{
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    }} <workgroup_size = [64 : index, 1 : index, 1 : index], subgroup_size = 64>
    builtin.module {{ llvm.func @stable_name({llvm_args}) attributes {{rocdl.kernel}} {{ llvm.return }} }}
  }}
}}
""")
    (tmp_path / "kernel.hsaco").write_bytes(_hsaco() if image is None else image)
    (tmp_path / "kernel_manifest.json").write_text(
        json.dumps(
            {
                "example": {
                    "entry": {
                        "stable": "stable_name",
                        "entry": entry,
                        "file": "kernel.hsaco",
                    }
                }
            }
        )
    )


def test_hip_metadata_resolves_linked_name_and_strongest_alignment(tmp_path):
    """LLVM's pointer alignment and the stronger stream assumption both apply."""
    _artifacts(tmp_path)
    metadata = _metadata(
        tmp_path, "example", "entry", image_loader=_hip_image, backend="HIP"
    )
    assert metadata[7] == (64, 1, 1)
    assert metadata[10] == "linked_entry"
    assert metadata[11] == [64]
    assert callable(create_hip_kernel("example", "entry", artifact_dir=tmp_path))


@pytest.mark.parametrize(
    "llvm_args",
    [
        "%arg0: !llvm.ptr<1>",
        "%arg0: !llvm.ptr<3>, %arg1: i32",
        "%arg0: !llvm.ptr<1>, %arg1: i64",
        "%arg0: !llvm.ptr<1> {llvm.byval = i8}, %arg1: i32",
        "%arg0: !llvm.ptr<1> {llvm.align = 3 : i32}, %arg1: i32",
        "%arg0: !llvm.ptr<1> {llvm.align = 0 : i32}, %arg1: i32",
    ],
)
def test_hip_rejects_unsupported_target_signature(tmp_path, llvm_args):
    """A different lowered ABI must fail before any GPU code is launched."""
    _artifacts(tmp_path, llvm_args=llvm_args)
    with pytest.raises(NotImplementedError):
        create_hip_kernel("example", "entry", artifact_dir=tmp_path)


@pytest.mark.parametrize("alignment", ["0 : index", "3 : index", "unknown"])
def test_hip_rejects_bad_stream_alignment(tmp_path, alignment):
    """Invalid stream assumptions cannot be treated as byte alignment one."""
    _artifacts(
        tmp_path,
        stream_args=f"%arg0: !stream.binding {{stream.alignment = {alignment}}}, %arg1: i32",
    )
    with pytest.raises(NotImplementedError, match="alignment"):
        create_hip_kernel("example", "entry", artifact_dir=tmp_path)


@pytest.mark.parametrize("replacement", ["rocdl.not_kernel", "rocdl.kernel = false"])
def test_hip_rejects_non_kernel_function(tmp_path, replacement):
    """Only a ROCDL kernel, not an ordinary or disabled function, can launch."""
    _artifacts(tmp_path)
    path = tmp_path / "phases" / "x.executable-targets.mlir"
    path.write_text(path.read_text().replace("rocdl.kernel", replacement))
    with pytest.raises(NotImplementedError, match="kernel"):
        create_hip_kernel("example", "entry", artifact_dir=tmp_path)


def test_hip_rejects_missing_stable_function(tmp_path):
    """A different target function is not silently treated as the export."""
    _artifacts(tmp_path)
    path = tmp_path / "phases" / "x.executable-targets.mlir"
    path.write_text(
        path.read_text().replace("llvm.func @stable_name", "llvm.func @other")
    )
    with pytest.raises(NotImplementedError, match="stable_name"):
        create_hip_kernel("example", "entry", artifact_dir=tmp_path)


def test_hip_rejects_missing_linked_symbol(tmp_path):
    """A stable MLIR name is not a substitute for the manifest's linked name."""
    _artifacts(tmp_path, entry="missing_entry")
    with pytest.raises((NotImplementedError, RuntimeError), match="missing_entry"):
        create_hip_kernel("example", "entry", artifact_dir=tmp_path)


def test_hip_rejects_non_hsaco_and_truncated_elf(tmp_path):
    """A bad code object cannot be passed blindly into the HIP driver."""
    _artifacts(tmp_path, image=b"not an HSACO")
    with pytest.raises((ValueError, RuntimeError), match="HSACO"):
        create_hip_kernel("example", "entry", artifact_dir=tmp_path)
    (tmp_path / "kernel.hsaco").write_bytes(_hsaco()[:100])
    with pytest.raises((ValueError, RuntimeError), match="HSACO"):
        create_hip_kernel("example", "entry", artifact_dir=tmp_path)


@pytest.mark.parametrize(
    ("function_info", "descriptor_info", "visibility", "section", "accepted"),
    [
        (0x12, 0x01, 0, 1, True),  # Global function, local descriptor.
        (0x02, 0x11, 0, 1, True),  # Local function, global descriptor.
        (0x22, 0x01, 3, 1, True),  # Weak, protected function.
        (0x02, 0x01, 0, 1, False),  # Local symbols are not loader-visible.
        (0x12, 0x11, 2, 1, False),  # Hidden symbols are not loader-visible.
        (0x12, 0x11, 0, 0, False),  # Undefined symbols are not exports.
        (0x12, 0x11, 0, 3, False),  # Section index is outside the ELF.
    ],
)
def test_hip_requires_a_resolvable_dynamic_kernel(
    tmp_path, function_info, descriptor_info, visibility, section, accepted
):
    """Only defined, visible global/weak functions or descriptors may launch."""
    image = bytearray(_hsaco())
    # The fixture has a null entry followed by a function and a descriptor.
    symbols = len(image) - 72
    for index, info in enumerate((function_info, descriptor_info), 1):
        struct.pack_into(
            "<BBH", image, symbols + index * 24 + 4, info, visibility, section
        )
    _artifacts(tmp_path, image=image)
    if accepted:
        assert callable(create_hip_kernel("example", "entry", artifact_dir=tmp_path))
    else:
        with pytest.raises(RuntimeError, match="Missing HSACO kernel symbol"):
            create_hip_kernel("example", "entry", artifact_dir=tmp_path)


def test_hip_rejects_out_of_bounds_symbol_name(tmp_path):
    """A corrupted string-table offset must not be used to resolve a kernel."""
    image = bytearray(_hsaco())
    struct.pack_into("<I", image, len(image) - 48, 0xFFFFFFFF)
    _artifacts(tmp_path, image=image)
    with pytest.raises(ValueError, match="Invalid or unsupported HSACO"):
        create_hip_kernel("example", "entry", artifact_dir=tmp_path)


@pytest.mark.parametrize(
    ("offset", "fmt", "value"),
    [
        (16, "<H", 1),  # Relocatable, not a linked shared object.
        (18, "<H", 62),  # x86-64, not AMDGPU.
        (40, "<Q", 0xFFFFFFFFFFFFFFFF),  # Section table outside the image.
        (58, "<H", 8),  # Section header is too small for ELF64.
        (64 + 2 * 64 + 40, "<I", 3),  # Symbol table links outside the table.
        (64 + 2 * 64 + 56, "<Q", 16),  # Symbol entries are too small.
    ],
)
def test_hip_rejects_invalid_hsaco_headers(tmp_path, offset, fmt, value):
    """Malformed or non-AMDGPU images must fail before reaching the HIP driver."""
    image = bytearray(_hsaco())
    struct.pack_into(fmt, image, offset, value)
    _artifacts(tmp_path, image=image)
    with pytest.raises(ValueError, match="Invalid or unsupported HSACO"):
        create_hip_kernel("example", "entry", artifact_dir=tmp_path)


def test_hip_driver_matches_pytorch_runtime_major(monkeypatch):
    """A different system HIP must not receive PyTorch's stream and pointers."""
    import kashi.iree_hip as hip

    class Function:
        def __call__(self, *_args):
            return 0

    class Library:
        def __getattr__(self, _name):
            return Function()

    loaded = []
    monkeypatch.setattr(hip, "_DRIVER", None)
    monkeypatch.setattr(torch.version, "hip", "7.15.26333")
    monkeypatch.setattr(hip.ctypes.util, "find_library", lambda _: "libamdhip64.so.5")
    monkeypatch.setattr(
        hip.ctypes, "CDLL", lambda name: loaded.append(name) or Library()
    )
    hip._driver()
    assert loaded == ["libamdhip64.so.7"]


def test_hip_module_cache_is_scoped_to_context(monkeypatch):
    """The same image cannot reuse a function loaded in another HIP context."""
    import kashi.iree_hip as hip

    class Driver:
        def __init__(self):
            self.loads = 0
            self.lookups = 0

        def hipModuleLoadData(self, module, image):
            self.loads += 1
            ctypes.cast(module, ctypes.POINTER(ctypes.c_void_p))[0] = 100 + self.loads
            return 0

        def hipModuleGetFunction(self, function, module, name):
            self.lookups += 1
            assert name == b"linked_entry"
            ctypes.cast(function, ctypes.POINTER(ctypes.c_void_p))[0] = (
                200 + self.lookups
            )
            return 0

    monkeypatch.setattr(hip, "_MODULES", {})
    monkeypatch.setattr(hip, "_FUNCTIONS", {})
    driver = Driver()
    first = hip._function_handle(driver, 10, b"hsaco", "linked_entry")
    again = hip._function_handle(driver, 10, b"hsaco", "linked_entry")
    other = hip._function_handle(driver, 20, b"hsaco", "linked_entry")
    assert first.value == again.value == 201
    assert other.value == 202
    assert (driver.loads, driver.lookups) == (2, 2)


def test_hip_driver_failures_are_reported(monkeypatch):
    """A failed module load is surfaced and not installed in the cache."""
    import kashi.iree_hip as hip

    class Driver:
        def hipModuleLoadData(self, module, image):
            return 209

        def hipGetErrorString(self, status):
            return b"invalid code object"

    monkeypatch.setattr(hip, "_MODULES", {})
    monkeypatch.setattr(hip, "_FUNCTIONS", {})
    with pytest.raises(RuntimeError, match="hipModuleLoadData.*invalid code object"):
        hip._function_handle(Driver(), 10, b"bad", "linked_entry")
    assert not hip._MODULES


def test_hip_launch_passes_grid_stream_and_parameters(monkeypatch):
    """The HIP driver receives the caller's stream and the original packed ABI."""
    import kashi.iree_hip as hip

    class Driver:
        def hipCtxGetCurrent(self, context):
            ctypes.cast(context, ctypes.POINTER(ctypes.c_void_p))[0] = 123
            return 0

        def hipModuleLoadData(self, module, image):
            assert ctypes.string_at(image, 5) == b"h\0aco"
            ctypes.cast(module, ctypes.POINTER(ctypes.c_void_p))[0] = 456
            return 0

        def hipModuleGetFunction(self, function, module, name):
            assert module.value == 456 and name == b"linked_entry"
            ctypes.cast(function, ctypes.POINTER(ctypes.c_void_p))[0] = 789
            return 0

        def hipModuleLaunchKernel(self, function, *args):
            assert function.value == 789
            assert args[:7] == (2, 3, 4, 64, 1, 1, 32)
            assert args[7].value == 999
            assert ctypes.cast(args[8][0], ctypes.POINTER(ctypes.c_uint64))[0] == 0x1234
            assert ctypes.cast(args[8][1], ctypes.POINTER(ctypes.c_uint32))[0] == 42
            assert args[9] is None
            return 0

    class Stream:
        cuda_stream = 999

    pointer = ctypes.c_uint64(0x1234)
    constant = ctypes.c_uint32(42)
    params = (ctypes.c_void_p * 2)(
        ctypes.addressof(pointer), ctypes.addressof(constant)
    )
    monkeypatch.setattr(hip, "_driver", lambda: Driver())
    monkeypatch.setattr(hip, "_MODULES", {})
    monkeypatch.setattr(hip, "_FUNCTIONS", {})
    hip._launch_hip(
        b"h\0aco", "linked_entry", 32, (2, 3, 4), (64, 1, 1), Stream(), params, "entry"
    )


def _compile_hip_kernel(tmp_path, source):
    """Compile one-dispatch MLIR with IREE and bind it as a direct HIP kernel."""
    import iree.compiler

    phases = tmp_path / "phases"
    phases.mkdir()
    binaries = tmp_path / "binaries"
    binaries.mkdir()
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    iree.compiler.compile_str(
        source,
        input_type="none",
        target_backends=["rocm"],
        extra_args=[
            f"--iree-rocm-target={arch}",
            f"--dump-compilation-phases-to={phases}",
            f"--iree-hal-dump-executable-files-to={binaries}",
            "--iree-hal-link-executables=false",
            # Kashi's embedded checkpoints print without location suffixes.
            "--mlir-print-debuginfo=false",
        ],
    )
    flow = next(phases.glob("*.flow.mlir")).read_text()
    (tmp_path / "flow.mlir").write_text(flow)
    executable = re.search(r"flow\.executable\s+private\s+@([\w.$-]+)", flow).group(1)
    export = re.search(r"flow\.executable\.export\s+public\s+@([\w.$-]+)", flow).group(
        1
    )
    hsaco = next(binaries.glob("*.hsaco"))
    (tmp_path / "kernel_manifest.json").write_text(
        json.dumps(
            {
                executable: {
                    export: {"stable": export, "entry": export, "file": str(hsaco)}
                }
            }
        )
    )
    return create_hip_kernel(executable, export, artifact_dir=tmp_path)


@pytest.mark.rocm
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="PyTorch ROCm device required",
)
def test_direct_hsaco_on_current_stream_and_graph(tmp_path):
    """A real IREE HSACO runs on the caller's stream, including graph replay."""
    kernel = _compile_hip_kernel(
        tmp_path,
        """module {
          func.func @add(%x: tensor<4xf32>) -> tensor<4xf32> {
            %r = arith.addf %x, %x : tensor<4xf32>
            return %r : tensor<4xf32>
          }
        }""",
    )
    options = {
        "workload": [],
        "argument_dims": [],
        "result_shapes": [[4]],
        "result_dtypes": [torch.float32],
        "tied_operands": [-1],
    }
    # A read-only view below the compiled alignment is staged through an
    # aligned copy, as for a row of vLLM's [3, N] mrope positions.
    misaligned = torch.arange(5, device="cuda", dtype=torch.float32)[1:]
    assert misaligned.data_ptr() % 64
    torch.testing.assert_close(
        kernel(misaligned, **options).cpu(),
        torch.arange(1, 5, dtype=torch.float32) * 2,
    )
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.arange(4, device="cuda", dtype=torch.float32)
        result = kernel(x, **options) + 1
    stream.synchronize()
    torch.testing.assert_close(
        result.cpu(), torch.arange(4, dtype=torch.float32) * 2 + 1
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel(x, **options)
    x.fill_(3)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured.cpu(), torch.full((4,), 6.0))


@pytest.mark.rocm
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="PyTorch ROCm device required",
)
def test_direct_hsaco_without_tensor_inputs(tmp_path):
    """A generator kernel with no tensor inputs writes on the current device.

    Decomposed vllm.mrope produces an arange-style dispatch taking no operands,
    so there is no input tensor to choose the output device from.
    """
    kernel = _compile_hip_kernel(
        tmp_path,
        """#map = affine_map<(d0) -> (d0)>
        module {
          func.func @iota() -> tensor<32xi64> {
            %e = tensor.empty() : tensor<32xi64>
            %r = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%e : tensor<32xi64>) {
            ^bb0(%out: i64):
              %i = linalg.index 0 : index
              %v = arith.index_cast %i : index to i64
              linalg.yield %v : i64
            } -> tensor<32xi64>
            return %r : tensor<32xi64>
          }
        }""",
    )
    result = kernel(
        workload=[],
        argument_dims=[],
        result_shapes=[[32]],
        result_dtypes=[torch.int64],
        tied_operands=[-1],
    )
    assert result.device == torch.device("cuda", torch.cuda.current_device())
    torch.cuda.synchronize()
    torch.testing.assert_close(result.cpu(), torch.arange(32))
