"""Run the ROCm Python tests under vgpu without changing the locked wheels."""

import ctypes
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def run_with_overlay(shim_dir, pytest_args):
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
                # The AMD SMI wheel prefers the SDK's absolute .so.27 path.
                # Let it fall back to the simulator's unversioned shim instead.
                if source.name.startswith("libamd_smi.so"):
                    continue
                if source.name.startswith(
                    ("libamdhip64.so", "libhsa-runtime64.so", "librocm_smi64.so")
                ):
                    source = shim_dir / source.name
                    if not source.is_file():
                        continue
                (lib / source.name).symlink_to(source)
            library_paths.extend((str(lib), str(lib / "rocm_sysdeps" / "lib")))

        # AITER discovers the runtime architecture by running a tool from PATH.
        bin_dir = overlay / "bin"
        bin_dir.mkdir()
        rocminfo = (shim_dir.parent / "vgpu-rocminfo").resolve(strict=True)
        (bin_dir / "rocminfo").symlink_to(rocminfo)

        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PATH"] = os.pathsep.join((str(bin_dir), env["PATH"]))
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (tmp, env.get("PYTHONPATH"))))
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            (*library_paths, env["LD_LIBRARY_PATH"])
        )
        return subprocess.call(
            [sys.executable, "-u", __file__, "--overlay", *pytest_args], env=env
        )


def run_pytest(args):
    import pytest

    if args[:1] != ["--require-pass"]:
        return pytest.main(
            args or ["-v", "-m", "rocm and not integration", "--cov", "--cov-report="]
        )

    class RequirePass:
        passed = 0

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed:
                self.passed += 1

        def pytest_sessionfinish(self, session, exitstatus):
            expected = session.testscollected
            if exitstatus == pytest.ExitCode.OK and self.passed != expected:
                print(f"Expected {expected} passes, got {self.passed}")
                session.exitstatus = pytest.ExitCode.TESTS_FAILED

    return pytest.main(args[1:], plugins=[RequirePass()])


def run_tests(shim_dir, pytest_args):
    ctypes.CDLL("libamdhip64.so.7", mode=ctypes.RTLD_GLOBAL)
    ctypes.CDLL("libhsa-runtime64.so.1", mode=ctypes.RTLD_GLOBAL)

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

    import amdsmi

    amdsmi.amdsmi_init()
    try:
        handles = amdsmi.amdsmi_get_processor_handles()
        assert len(handles) == 1, handles
        arch = amdsmi.amdsmi_get_gpu_asic_info(handles[0])["target_graphics_version"]
        assert arch == "gfx942", arch
    finally:
        amdsmi.amdsmi_shut_down()

    rocminfo = subprocess.check_output(["rocminfo"], text=True)
    assert any(line.split() == ["Name:", "gfx942"] for line in rocminfo.splitlines())
    return run_pytest(pytest_args)


if __name__ == "__main__":
    shim_dir = Path(os.environ["VGPU_SHIM_DIR"])
    args = sys.argv[1:]
    if args[:1] == ["--overlay"]:
        sys.exit(run_tests(shim_dir, args[1:]))
    sys.exit(run_with_overlay(shim_dir, args))
