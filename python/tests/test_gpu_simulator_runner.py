"""Exercise GPU runner selection and commands without requiring a GPU."""

import _ctypes
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_RUNNER_PATH = Path(__file__).resolve().parents[2] / "scripts" / "test_gpu_simulator.py"
_SPEC = importlib.util.spec_from_file_location("gpu_simulator_runner", _RUNNER_PATH)
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)

requires_linux_simulator = pytest.mark.skipif(
    sys.platform != "linux", reason="PantheonSim requires Linux"
)


def test_auto_prefers_usable_physical_device():
    assert runner.choose_mode("auto", True) == "physical"
    assert runner.choose_mode("auto", False) == "simulator"


def test_explicit_modes_do_not_silently_change():
    assert runner.choose_mode("simulator", True) == "simulator"
    with pytest.raises(RuntimeError, match="physical"):
        runner.choose_mode("physical", False)


@pytest.mark.parametrize(
    ("backend", "profile"), [("cuda", "nvidia/a100"), ("rocm", "amd/mi300x")]
)
def test_simulator_wraps_vendor_python_before_imports(backend, profile):
    command = runner.execution_command(
        mode="simulator",
        backend=backend,
        python="/vendor env/bin/python",
        simulator="/sim path/vgpu",
        tests=["python/tests/example.py::test_gpu"],
    )
    assert command == [
        "/sim path/vgpu",
        "run",
        "--gpu",
        profile,
        *(["--preload"] if backend == "cuda" else []),
        "/vendor env/bin/python",
        str(_RUNNER_PATH),
        "--run-simulated-rocm-tests" if backend == "rocm" else "--run-tests",
        backend,
        "python/tests/example.py::test_gpu",
    ]


def test_physical_command_does_not_involve_simulator():
    command = runner.execution_command(
        mode="physical",
        backend="cuda",
        python="python-cuda",
        simulator=None,
        tests=["x"],
    )
    assert command == ["python-cuda", str(_RUNNER_PATH), "--run-tests", "cuda", "x"]


def test_auto_requires_simulator_if_no_device(monkeypatch, capsys):
    monkeypatch.setattr(runner, "probe_physical", lambda *_: False)
    monkeypatch.setattr(runner.shutil, "which", lambda _: None)
    monkeypatch.setattr(runner.sys, "platform", "linux")
    assert runner.main(["--backend", "rocm", "--python", "rocm-python"]) != 0
    assert "vgpu" in capsys.readouterr().err


def test_non_linux_simulation_is_an_explicit_failure(monkeypatch, capsys):
    monkeypatch.setattr(runner, "probe_physical", lambda *_: False)
    monkeypatch.setattr(runner.sys, "platform", "darwin")
    assert runner.main(["--backend", "cuda"]) != 0
    assert "Linux" in capsys.readouterr().err


def test_wrong_torch_build_is_not_mistaken_for_missing_hardware(monkeypatch):
    monkeypatch.setattr(runner, "physical_device_present", lambda _: True)
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess([], 11),
    )
    with pytest.raises(RuntimeError, match="PyTorch"):
        runner.probe_physical("cuda", "wrong-python")


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_default_selection_runs_native_and_iree_graphs(backend):
    selected = runner.default_tests(backend)
    graph = (
        "python/tests/test_iree_execution.py::"
        "test_iree_graph_executes_dynamic_tensors_on_current_stream"
    )
    assert graph + "[native]" in selected
    assert graph + "[iree]" in selected
    assert any(
        "test_runtime_dynamic_results_alias_and_lifetime" in node for node in selected
    )


def test_simulator_failure_propagates(monkeypatch):
    monkeypatch.setattr(runner, "probe_physical", lambda *_: False)
    monkeypatch.setattr(runner.sys, "platform", "linux")
    monkeypatch.setattr(runner.shutil, "which", lambda _: "/sim/vgpu")
    monkeypatch.setattr(runner.subprocess, "call", lambda *_args, **_kwargs: 37)
    assert runner.main(["--backend", "cuda", "--python", "cuda-python"]) == 37


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_auto_uses_physical_without_needing_simulator(monkeypatch, backend):
    commands = []
    monkeypatch.setattr(runner, "probe_physical", lambda *_: True)
    monkeypatch.setattr(runner.shutil, "which", lambda _: None)
    monkeypatch.setattr(
        runner.subprocess, "call", lambda command, **_: commands.append(command) or 0
    )
    assert runner.main(["--backend", backend, "--python", "vendor-python"]) == 0
    assert commands[0][:3] == ["vendor-python", str(_RUNNER_PATH), "--run-tests"]


def test_forced_simulator_never_probes_or_uses_physical_gpu(monkeypatch):
    commands = []
    monkeypatch.setattr(
        runner, "probe_physical", lambda *_: pytest.fail("physical probe called")
    )
    monkeypatch.setattr(runner.sys, "platform", "linux")
    monkeypatch.setattr(runner.shutil, "which", lambda _: "/sim/vgpu")
    monkeypatch.setattr(
        runner.subprocess, "call", lambda command, **_: commands.append(command) or 0
    )
    assert runner.main(["--backend", "cuda", "--mode", "simulator"]) == 0
    assert commands[0][:5] == ["/sim/vgpu", "run", "--gpu", "nvidia/a100", "--preload"]


def test_requested_nodes_replace_defaults(monkeypatch):
    commands = []
    monkeypatch.setattr(runner, "probe_physical", lambda *_: True)
    monkeypatch.setattr(
        runner.subprocess, "call", lambda command, **_: commands.append(command) or 0
    )
    assert runner.main(["--backend", "cuda", "--test", "example.py::test_gpu"]) == 0
    assert commands[0][4:] == ["example.py::test_gpu"]


def test_skipped_collection_fails_the_run():
    guard = runner.NoSkippedTests()
    guard.pytest_collectreport(type("Report", (), {"skipped": True})())
    session = type("Session", (), {"exitstatus": 0})()
    guard.pytest_sessionfinish(session, 0)
    assert session.exitstatus == 1


def test_stale_installed_package_is_rejected(monkeypatch, capsys):
    torch = SimpleNamespace(
        version=SimpleNamespace(cuda="13.0", hip=None),
        cuda=SimpleNamespace(is_available=lambda: True),
    )
    monkeypatch.setitem(runner.sys.modules, "torch", torch)
    monkeypatch.setitem(
        runner.sys.modules,
        "kashi",
        SimpleNamespace(__file__="/other/kashi/__init__.py"),
    )
    assert runner.run_tests("cuda", ["example.py::test_gpu"]) != 0
    assert "this checkout" in capsys.readouterr().err


def test_skipped_gpu_tests_fail_the_run():
    guard = runner.NoSkippedTests()
    guard.pytest_runtest_logreport(type("Report", (), {"skipped": True})())
    session = type("Session", (), {"exitstatus": 0})()
    guard.pytest_sessionfinish(session, 0)
    assert session.exitstatus == 1


@requires_linux_simulator
def test_rocm_simulator_overlays_torch_and_sdk_without_altering_installation(
    tmp_path, monkeypatch
):
    packages = tmp_path / "user packages"
    torch = packages / "torch"
    core = packages / "_rocm_sdk_core"
    for package in (torch, core):
        (package / "lib").mkdir(parents=True)
    (torch / "nested").mkdir()
    (torch / "nested" / "__init__.py").write_text("value = 1\n")
    (torch / "lib" / "libamdhip64.so").write_text("original torch HIP")
    (core / "lib" / "libamdhip64.so.7").write_text("original SDK HIP")
    (core / "lib" / "libhsa-runtime64.so.1").write_text("original HSA")
    (core / "lib" / "librocm_kpack.so.0").write_text("SDK kpack")
    sysdeps = core / "lib" / "rocm_sysdeps" / "lib"
    sysdeps.mkdir(parents=True)
    (sysdeps / "librocm_sysdeps_numa.so.1").symlink_to(_ctypes.__file__)
    (core / "__init__.py").write_text("")
    (packages / "user_module.py").write_text("value = 'visible'\n")
    result = tmp_path / "child result.json"
    (torch / "__init__.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "import _rocm_sdk_core, user_module\n"
        "import ctypes\n"
        "ctypes.CDLL('librocm_sysdeps_numa.so.1')\n"
        "from . import nested\n"
        "p = Path(__file__).parent\n"
        "c = Path(_rocm_sdk_core.__file__).parent\n"
        "Path(os.environ['OVERLAY_RESULT']).write_text(json.dumps({\n"
        "    'torch': str(p), 'core': str(c),\n"
        "    'torch_hip': str((p / 'lib/libamdhip64.so').resolve()),\n"
        "    'sdk_hip': str((c / 'lib/libamdhip64.so.7').resolve()),\n"
        "    'sdk_hsa': str((c / 'lib/libhsa-runtime64.so.1').resolve()),\n"
        "    'kpack': (c / 'lib/librocm_kpack.so.0').read_text(),\n"
        "    'ld_path': os.environ['LD_LIBRARY_PATH'],\n"
        "    'pythonpath': os.environ['PYTHONPATH'],\n"
        "    'user': user_module.value,\n"
        "}))\n"
        "version = SimpleNamespace(hip='10.0', cuda=None)\n"
        "cuda = SimpleNamespace(is_available=lambda: True)\n"
    )
    (packages / "kashi").mkdir()
    (packages / "kashi" / "__init__.py").write_text(
        f"__file__ = {str(runner.ROOT / 'python/src/kashi/__init__.py')!r}\n"
    )
    (packages / "pytest.py").write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "def main(args, **kwargs):\n"
        "    Path(os.environ['OVERLAY_ARGS']).write_text(json.dumps(args))\n"
        "    return 37\n"
    )
    shim_dir = tmp_path / "simulator build" / "shim"
    shim_dir.mkdir(parents=True)
    (shim_dir / "libamdhip64.so.6").symlink_to(_ctypes.__file__)
    simulator = shim_dir.parent / "vgpu"
    simulator.write_text('#!/bin/sh\nshift 3\nexec "$@"\n')
    simulator.chmod(0o755)
    monkeypatch.setenv("PYTHONPATH", str(packages))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing library path")
    monkeypatch.setenv("OVERLAY_RESULT", str(result))
    args_file = tmp_path / "pytest args.json"
    monkeypatch.setenv("OVERLAY_ARGS", str(args_file))
    temporary_root = tmp_path / "temporary files"
    temporary_root.mkdir()
    monkeypatch.setattr(runner.tempfile, "tempdir", str(temporary_root))
    selected_python = tmp_path / "python with spaces"
    selected_python.symlink_to(sys.executable)

    assert (
        runner.main(
            [
                "--backend",
                "rocm",
                "--mode",
                "simulator",
                "--python",
                str(selected_python),
                "--simulator",
                str(simulator),
                "--test",
                "node with spaces",
            ]
        )
        == 37
    )
    observed = json.loads(result.read_text())
    assert json.loads(args_file.read_text())[-1] == "node with spaces"
    assert observed["user"] == "visible"
    assert observed["kpack"] == "SDK kpack"
    assert observed["torch_hip"] == observed["sdk_hip"] == observed["sdk_hsa"]
    assert observed["sdk_hip"] == str(Path(_ctypes.__file__).resolve())
    assert str(packages) in observed["pythonpath"].split(os.pathsep)
    assert "/existing library path" in observed["ld_path"].split(os.pathsep)
    assert str(Path(observed["core"]) / "lib") in observed["ld_path"].split(os.pathsep)
    assert not Path(observed["torch"]).exists()
    assert not Path(observed["core"]).exists()
    assert (torch / "lib/libamdhip64.so").read_text() == "original torch HIP"
    assert (core / "lib/libamdhip64.so.7").read_text() == "original SDK HIP"
    assert (core / "lib/libhsa-runtime64.so.1").read_text() == "original HSA"
    assert not (torch / "nested" / "__pycache__").exists()


@requires_linux_simulator
def test_rocm_simulator_reports_missing_hip_shim(tmp_path, monkeypatch, capsys):
    simulator = tmp_path / "vgpu"
    simulator.write_text("#!/bin/sh\nexit 0\n")
    simulator.chmod(0o755)
    assert (
        runner.main(
            ["--backend", "rocm", "--mode", "simulator", "--simulator", str(simulator)]
        )
        == 1
    )
    assert "HIP shim" in capsys.readouterr().err


@requires_linux_simulator
def test_rocm_simulator_reports_package_discovery_failure(tmp_path, capsys):
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "libamdhip64.so.6").symlink_to(_ctypes.__file__)
    simulator = tmp_path / "vgpu"
    simulator.write_text("#!/bin/sh\nexit 0\n")
    simulator.chmod(0o755)
    python = tmp_path / "broken python"
    python.write_text('#!/bin/sh\necho "package lookup failed" >&2\nexit 42\n')
    python.chmod(0o755)
    assert (
        runner.main(
            [
                "--backend",
                "rocm",
                "--mode",
                "simulator",
                "--simulator",
                str(simulator),
                "--python",
                str(python),
            ]
        )
        == 1
    )
    error = capsys.readouterr().err
    assert "PyTorch" in error
    assert "package lookup failed" in error


@requires_linux_simulator
def test_rocm_simulator_cleans_overlay_when_shim_load_fails(
    tmp_path, monkeypatch, capfd
):
    packages = tmp_path / "packages"
    torch = packages / "torch"
    (torch / "lib").mkdir(parents=True)
    (torch / "__init__.py").write_text("")
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "libamdhip64.so.6").write_text("not a shared library")
    simulator = tmp_path / "vgpu"
    simulator.write_text('#!/bin/sh\nshift 3\nexec "$@"\n')
    simulator.chmod(0o755)
    monkeypatch.setenv("PYTHONPATH", str(packages))
    monkeypatch.setattr(runner.tempfile, "tempdir", str(tmp_path))
    assert (
        runner.main(
            [
                "--backend",
                "rocm",
                "--mode",
                "simulator",
                "--simulator",
                str(simulator),
                "--python",
                sys.executable,
            ]
        )
        == 1
    )
    assert "cannot load PantheonSim HIP shim" in capfd.readouterr().err
    assert not list(tmp_path.glob("kashi-rocm-*"))
    assert (shim / "libamdhip64.so.6").read_text() == "not a shared library"
