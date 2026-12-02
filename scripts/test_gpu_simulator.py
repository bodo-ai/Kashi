#!/usr/bin/env python3
"""Run focused IREE GPU tests on a real device or PantheonSim.

Examples (use the Python belonging to the named vendor's PyTorch environment):

  python scripts/test_gpu_simulator.py --backend cuda --python /envs/cuda/bin/python
  python scripts/test_gpu_simulator.py --backend rocm --python /envs/rocm/bin/python \
      --simulator /path/to/pantheonsim/build/vgpu

The simulator is resolved as `vgpu` on PATH unless --simulator is supplied.
Use --mode simulator to force it, or --mode physical to forbid it. PantheonSim
requires Linux and a build with the libraries for the chosen GPU. Its documented
HIP shim supports ROCm 6/7; compatibility with other releases is not assured.
Both environments need pytest, torch, vLLM (the shared test fixtures import it),
IREE compiler/runtime and an editable kashi install for this checkout.
Integration tests are deselected.
Simulation is functional, not a substitute for testing on a physical GPU.
"""

import argparse
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
# The pinned IREE compiler recognizes sm_80, unlike its unsupported sm_90.
PROFILES = {"cuda": "nvidia/a100", "rocm": "amd/mi300x"}

# Probe in a fresh process: importing torch in the parent would precede vgpu's
# LD_PRELOAD in the simulated process and can permanently initialize a driver.
PROBE = """
import sys
try:
    import torch
except Exception as exc:
    print(f'Could not import PyTorch: {exc}', file=sys.stderr)
    sys.exit(12)
backend = sys.argv[1]
if (backend == 'rocm' and not torch.version.hip) or (backend == 'cuda' and (not torch.version.cuda or torch.version.hip)):
    print(f'PyTorch does not match the requested {backend} backend', file=sys.stderr)
    sys.exit(11)
sys.exit(0 if torch.cuda.is_available() else 10)
"""


def default_tests(backend):
    runtime = (
        "python/tests/test_iree_runtime.py::"
        "test_runtime_dynamic_results_alias_and_lifetime"
    )
    graph = (
        "python/tests/test_iree_execution.py::"
        "test_iree_graph_executes_dynamic_tensors_on_current_stream"
    )
    if backend == "rocm":
        return [
            runtime,
            graph + "[iree]",
            graph + "[native]",
            "python/tests/test_iree_hip.py::test_direct_hsaco_on_current_stream_and_graph",
        ]
    return [
        runtime,
        graph + "[iree]",
        graph + "[native]",
        "python/tests/test_iree_cuda.py::test_direct_ptx_uses_independent_output_offset_and_current_stream",
        "python/tests/test_iree_cuda.py::test_direct_ptx_preserves_tied_operand_identity",
    ]


def physical_device_present(backend):
    """Require a real kernel device node as well as PyTorch discovery."""
    if sys.platform != "linux":
        return False
    shim = os.environ.get("VGPU_SHIM_DIR")
    if shim and any(
        shim in os.environ.get(name, "").split(os.pathsep)
        for name in ("LD_LIBRARY_PATH", "LD_PRELOAD")
    ):
        # PantheonSim's CI action can make torch discover a virtual device
        # outside vgpu run. Never mislabel that discovery as physical hardware.
        return False
    node = Path("/dev/nvidiactl" if backend == "cuda" else "/dev/kfd")
    try:
        return stat.S_ISCHR(node.stat().st_mode)
    except OSError:
        return False


def probe_physical(backend, python):
    if not physical_device_present(backend):
        return False
    result = subprocess.run([python, "-c", PROBE, backend], check=False)
    if result.returncode == 0:
        return True
    if result.returncode == 10:
        return False
    if result.returncode == 11:
        raise RuntimeError(f"PyTorch in {python!r} is not a {backend} build")
    raise RuntimeError(f"PyTorch hardware probe failed (exit {result.returncode})")


def choose_mode(requested, available):
    if requested == "physical" and not available:
        raise RuntimeError("No usable physical GPU for the requested backend")
    if requested == "auto":
        return "physical" if available else "simulator"
    return requested


def execution_command(mode, backend, python, simulator, tests):
    command = [python, str(SCRIPT), "--run-tests", backend, *tests]
    if mode == "simulator":
        # --preload is essential for Python/PyTorch's indirect library loads.
        return [simulator, "run", "--gpu", PROFILES[backend], "--preload", *command]
    return command


class NoSkippedTests:
    """GPU test runs must not succeed by skipping missing dependencies/devices."""

    def __init__(self):
        self.skipped = False

    def pytest_runtest_logreport(self, report):
        self.skipped |= report.skipped

    def pytest_collectreport(self, report):
        self.skipped |= report.skipped

    def pytest_sessionfinish(self, session, exitstatus):
        if self.skipped and exitstatus == 0:
            print(
                "GPU run contained skipped tests; treating it as a failure",
                file=sys.stderr,
            )
            session.exitstatus = 1


def run_tests(backend, tests):
    # This process is started by vgpu, so all loader setup precedes torch import.
    try:
        import torch

        if (backend == "rocm" and not torch.version.hip) or (
            backend == "cuda" and (not torch.version.cuda or torch.version.hip)
        ):
            raise RuntimeError(f"PyTorch is not a {backend} build")
        if not torch.cuda.is_available():
            raise RuntimeError(f"PyTorch cannot access the requested {backend} device")
        import kashi

        if Path(kashi.__file__).resolve().parent != ROOT / "python" / "src" / "kashi":
            raise RuntimeError("kashi must be installed editable from this checkout")
        import pytest

        return int(
            pytest.main(
                ["-vv", "-rs", "-m", "not integration", *tests],
                plugins=[NoSkippedTests()],
            )
        )
    except (ImportError, RuntimeError) as exc:
        print(f"GPU test setup failed: {exc}", file=sys.stderr)
        return 1


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--run-tests":
        return run_tests(args[1], args[2:])

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--backend", choices=PROFILES, required=True)
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python with the matching vendor's PyTorch",
    )
    parser.add_argument(
        "--simulator", default="vgpu", help="PantheonSim vgpu executable or PATH name"
    )
    parser.add_argument(
        "--mode", choices=("auto", "physical", "simulator"), default="auto"
    )
    parser.add_argument(
        "--test",
        action="append",
        dest="tests",
        help="Override test nodes; repeat as needed",
    )
    options = parser.parse_args(args)
    try:
        available = (
            False
            if options.mode == "simulator"
            else probe_physical(options.backend, options.python)
        )
        mode = choose_mode(options.mode, available)
        simulator = None
        if mode == "simulator":
            if sys.platform != "linux":
                raise RuntimeError("PantheonSim requires Linux")
            simulator = shutil.which(options.simulator)
            if not simulator:
                raise RuntimeError(
                    f"PantheonSim executable {options.simulator!r} not found; "
                    "supply --simulator or put vgpu on PATH"
                )
        tests = options.tests or default_tests(options.backend)
        print(f"Running {options.backend} GPU tests on {mode}", flush=True)
        return subprocess.call(
            execution_command(mode, options.backend, options.python, simulator, tests),
            cwd=ROOT,
        )
    except (OSError, RuntimeError) as exc:
        print(f"GPU test runner: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
