"""Let IREE's MLIR Python bindings share a process with FlyDSL's.

vLLM's ROCm build imports FlyDSL (through AITER). FlyDSL and IREE each bundle a
different build of ``libMLIRPythonSupport-mlir.so``. glibc identifies a loaded
library by its SONAME, so whichever package is imported second gets the first
one's copy. That fails with an undefined symbol or aborts in nanobind, depending
on the order.

When FlyDSL is installed, IREE's bindings are therefore loaded from a cached
copy in which that library has a unique name. The installed package is not
modified.
"""

import hashlib
import os
import shutil
import sys
import tempfile
from importlib.machinery import PathFinder
from importlib.util import find_spec, spec_from_file_location
from pathlib import Path

_PACKAGE = "iree.compiler._mlir_libs"
_SONAME = b"libMLIRPythonSupport-mlir.so"
# The same length, so it can replace the original in ELF string tables.
_UNIQUE_SONAME = b"libMLIRPythonSupport-iree.so"
# Large, and does not depend on the renamed library.
_COMPILER = "libIREECompiler.so"


class _Finder:
    """Find IREE's native package in its renamed copy."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname != _PACKAGE or find_spec("flydsl") is None:
            return None
        spec = PathFinder.find_spec(fullname, path)
        if spec is None or spec.origin is None:
            return None
        package = _renamed_copy(Path(spec.origin).parent)
        return spec_from_file_location(
            fullname,
            package / "__init__.py",
            submodule_search_locations=[str(package)],
        )


def install() -> None:
    """Redirect later imports of IREE's native package, where needed.

    Raises:
        ImportError: FlyDSL is installed and IREE's original bindings are
            already loaded. They cannot be replaced, and importing FlyDSL later
            would abort the process.
    """
    if sys.platform != "linux":
        return
    loaded = sys.modules.get(_PACKAGE)
    # Only the original bindings have a library with this name beside them.
    if (
        loaded is not None
        and Path(loaded.__file__).with_name(_SONAME.decode()).exists()
        and find_spec("flydsl") is not None
    ):
        raise ImportError(
            "iree.compiler was imported before kashi, so its MLIR bindings "
            "conflict with FlyDSL's. Import kashi before iree.compiler."
        )
    if _Finder not in sys.meta_path:
        sys.meta_path.insert(0, _Finder)


def _renamed_copy(source: Path) -> Path:
    """Return a cached copy of the package directory ``source`` that uses the
    unique library name, or ``source`` itself if nothing uses the original name.
    Files that do not mention the library are symlinks."""
    old, new = (b"\0" + name + b"\0" for name in (_SONAME, _UNIQUE_SONAME))
    renamed = {}
    digest = hashlib.sha256(os.fsencode(source.resolve()))
    for file in sorted(source.glob("*.so")):
        if file.name == _COMPILER:
            continue
        content = file.read_bytes()
        if old in content:
            renamed[file.name] = content.replace(old, new)
            digest.update(content)
    if not renamed:
        return source

    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    cache = cache / "kashi" / "iree-libs"
    package = cache / digest.hexdigest()
    if package.exists():
        return package

    # Build the copy under a temporary name and rename it when complete, so
    # that other processes never see a partial copy.
    cache.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=cache))
    try:
        for file in source.resolve().iterdir():
            if file.name in renamed:
                name = file.name.replace(_SONAME.decode(), _UNIQUE_SONAME.decode())
                (stage / name).write_bytes(renamed[file.name])
            elif file.name != "__pycache__":
                (stage / file.name).symlink_to(file)
        try:
            stage.rename(package)
        except OSError:
            # Another process may have finished the same copy first.
            if not package.exists():
                raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return package
