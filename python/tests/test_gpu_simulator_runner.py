"""Exercise GPU runner selection and commands without requiring a GPU."""

import importlib.util
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

_RUNNER_PATH = Path(__file__).resolve().parents[2] / "scripts" / "test_gpu_simulator.py"
_SPEC = importlib.util.spec_from_file_location("gpu_simulator_runner", _RUNNER_PATH)
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)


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
        "--preload",
        "/vendor env/bin/python",
        str(_RUNNER_PATH),
        "--run-tests",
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
    assert runner.main(["--backend", "rocm", "--python", "rocm-python"]) == 37


def test_auto_uses_physical_without_needing_simulator(monkeypatch):
    commands = []
    monkeypatch.setattr(runner, "probe_physical", lambda *_: True)
    monkeypatch.setattr(runner.shutil, "which", lambda _: None)
    monkeypatch.setattr(
        runner.subprocess, "call", lambda command, **_: commands.append(command) or 0
    )
    assert runner.main(["--backend", "cuda", "--python", "cuda-python"]) == 0
    assert commands[0][:3] == ["cuda-python", str(_RUNNER_PATH), "--run-tests"]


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
    assert runner.main(["--backend", "rocm", "--mode", "simulator"]) == 0
    assert commands[0][:5] == ["/sim/vgpu", "run", "--gpu", "amd/mi300x", "--preload"]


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
