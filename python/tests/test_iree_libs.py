"""IREE's MLIR bindings must coexist with FlyDSL's in one process.

Both ship a ``libMLIRPythonSupport-mlir.so``, and the dynamic loader reuses
whichever one was loaded first. Each test needs a fresh process because native
libraries stay loaded.
"""

import os
import shutil
import subprocess
import sys
from importlib.util import find_spec

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="library reuse by SONAME is specific to Linux"
)

_USE_IREE = """
with ir.Context() as context:
    assert ir.Module.parse("module {}", context).operation.verify()
"""


def _run_process(code, cache, *, python_path=None):
    env = {**os.environ, "XDG_CACHE_HOME": str(cache)}
    if python_path is not None:
        env["PYTHONPATH"] = str(python_path)
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _run(code, cache, *, python_path=None):
    result = _run_process(code, cache, python_path=python_path)
    assert result.returncode == 0, result.stderr
    # nanobind reports type clashes between the libraries as warnings.
    assert "nanobind" not in result.stderr


def test_import_after_library_with_same_soname(tmp_path):
    """Reproduce the clash without FlyDSL, which only ROCm environments have."""
    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if compiler is None:
        pytest.skip("a C compiler is required")
    package = tmp_path / "flydsl"
    package.mkdir()
    subprocess.run(
        [
            compiler,
            *("-shared", "-fPIC", "-x", "c", os.devnull),
            "-Wl,-soname,libMLIRPythonSupport-mlir.so",
            *("-o", str(package / "support.so")),
        ],
        check=True,
    )
    (package / "__init__.py").write_text(
        "import ctypes, pathlib\n"
        "ctypes.CDLL(str(pathlib.Path(__file__).with_name('support.so')))\n"
    )
    code = "import flydsl\nfrom kashi.importer import ir\n" + _USE_IREE
    cache = tmp_path / "cache"
    _run(code, cache, python_path=tmp_path)
    # The second process reuses the libraries cached by the first.
    _run(code, cache, python_path=tmp_path)


@pytest.fixture
def empty_flydsl(tmp_path):
    """Directory with an empty ``flydsl``, for checks that only need it installed."""
    path = tmp_path / "empty_flydsl"
    (path / "flydsl").mkdir(parents=True)
    (path / "flydsl" / "__init__.py").touch()
    return path


def test_rejects_iree_imported_before_kashi(tmp_path, empty_flydsl):
    # A caller that retries the import must get the error again.
    code = """
import iree.compiler
for _ in range(2):
    try:
        import kashi
    except ImportError as error:
        print(error)
"""
    result = _run_process(code, tmp_path, python_path=empty_flydsl)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("Import kashi before iree.compiler") == 2


def test_allows_iree_before_kashi_without_flydsl(tmp_path):
    # A None entry makes an installed package look missing.
    code = """
import sys
sys.modules["flydsl"] = None
import iree.compiler
from kashi.importer import ir
"""
    _run(code + _USE_IREE, tmp_path)


def test_kashi_can_be_reloaded_after_iree(tmp_path, empty_flydsl):
    code = """
import importlib
import kashi
from kashi.importer import ir
importlib.reload(kashi)
importlib.reload(kashi._iree_libs).install()
"""
    _run(code + _USE_IREE, tmp_path, python_path=empty_flydsl)


_requires_flydsl = pytest.mark.skipif(
    find_spec("flydsl") is None, reason="FlyDSL is not installed"
)


@_requires_flydsl
def test_flydsl_does_not_share_nanobind_state_with_iree(tmp_path):
    """Renaming the library is not enough if both packages share nanobind state.

    They use the same nanobind domain and C++ type names, so only their
    different nanobind ABI versions keep their types apart. If this fails after
    an upgrade, one of them must be built with a unique
    ``MLIR_BINDINGS_PYTHON_NB_DOMAIN``.
    """
    code = """
import ctypes

api = ctypes.pythonapi
api.PyInterpreterState_Get.restype = ctypes.c_void_p
api.PyInterpreterState_GetDict.argtypes = [ctypes.c_void_p]
# The result is a borrowed reference, but a py_object result would be released.
api.PyInterpreterState_GetDict.restype = ctypes.c_void_p


def states():
    address = api.PyInterpreterState_GetDict(api.PyInterpreterState_Get())
    state = ctypes.cast(address, ctypes.py_object).value
    return {key for key in state if str(key).startswith("__nb_internals_")}


from kashi.importer import ir
iree = states()
assert iree, "nanobind state not found; has nanobind changed where it is stored?"
import flydsl._mlir.ir
assert states() - iree, f"FlyDSL shares IREE's nanobind state: {iree}"
"""
    _run(code, tmp_path)


@_requires_flydsl
@pytest.mark.parametrize("flydsl_first", [True, False])
def test_coexists_with_flydsl(tmp_path, flydsl_first):
    imports = ["import flydsl._mlir.ir as fly_ir", "from kashi.importer import ir"]
    if not flydsl_first:
        imports.reverse()
    use_flydsl = """
with fly_ir.Context() as context:
    assert fly_ir.Module.parse("module {}", context).operation.verify()
"""
    _run("\n".join(imports) + use_flydsl + _USE_IREE, tmp_path)
