"""Run the ROCm Python tests under vgpu without changing the locked wheels."""

import ctypes
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def run_with_overlay(shim_dir):
    # The SDK opens HIP by absolute path, so LD_LIBRARY_PATH alone is not enough.
    with TemporaryDirectory() as tmp:
        overlay = Path(tmp)
        library_paths = [str(shim_dir)]
        for name in ("torch", "_rocm_sdk_core"):
            package = Path(importlib.util.find_spec(name).origin).parent
            target = overlay / name
            lib = target / "lib"
            lib.mkdir(parents=True)
            for source in package.iterdir():
                if source.name != "lib":
                    (target / source.name).symlink_to(source)
            for source in (package / "lib").iterdir():
                if source.name.startswith(
                    ("libamdhip64.so", "libhsa-runtime64.so", "librocm_smi64.so")
                ):
                    source = shim_dir / source.name
                    if not source.is_file():
                        continue
                (lib / source.name).symlink_to(source)
            library_paths.extend((str(lib), str(lib / "rocm_sysdeps" / "lib")))

        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = os.pathsep.join((tmp, env["PYTHONPATH"]))
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            (*library_paths, env["LD_LIBRARY_PATH"])
        )
        return subprocess.call([sys.executable, "-u", __file__, "overlay"], env=env)


def run_tests(shim_dir):
    ctypes.CDLL("libamdhip64.so.7", mode=ctypes.RTLD_GLOBAL)
    ctypes.CDLL("libhsa-runtime64.so.1", mode=ctypes.RTLD_GLOBAL)

    import pytest
    import torch

    shim = (shim_dir / "libamdhip64.so.7").resolve(strict=True)
    with open("/proc/self/maps") as maps:
        mapped = {Path(line.split()[-1]) for line in maps if "libamdhip64" in line}
    assert mapped == {shim}, mapped
    assert torch.version.hip and not torch.version.cuda
    assert torch.cuda.is_available()
    props = torch.cuda.get_device_properties(0)
    assert props.gcnArchName.split(":", 1)[0] == "gfx942", props
    x = torch.tensor([-1.0, 2.0], device="cuda")
    assert x.relu().cpu().tolist() == [0.0, 2.0]
    print(f"ROCm PyTorch {torch.__version__}: ReLU passed on {props.name}")

    return pytest.main(
        [
            "-q",
            "-m",
            "rocm",
            "--cov",
            "--cov-report=",
            "python/tests/test_iree_sigmoid.py",
        ]
    )


if __name__ == "__main__":
    shim_dir = Path(os.environ["VGPU_SHIM_DIR"])
    sys.exit(run_with_overlay(shim_dir) if len(sys.argv) == 1 else run_tests(shim_dir))
