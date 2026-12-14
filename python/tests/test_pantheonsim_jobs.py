"""Exercise PantheonSim selection against a pull request's Git history."""

import subprocess
import sys
from pathlib import Path

import pytest

SELECTOR = Path(__file__).resolve().parents[2] / ".github/scripts/pantheonsim_jobs.py"
BASE = """\
@pytest.mark.parametrize('x', [pytest.param(1, marks=pytest.mark.cuda)])
def test_existing(x):
    assert x
"""


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (BASE.replace("assert x", "assert x == 1") + "def test_cpu(): pass", set()),
        ("", set()),
        (BASE + "@cuda_gpu_required\ndef test_cuda(): pass", {"cuda"}),
        (BASE + "@cuda_codegen_only\ndef test_compile(): pass", {"cuda"}),
        (BASE + "@pytest.mark.rocm\ndef test_hip(): pass", {"rocm"}),
        (
            BASE.replace("pytest.mark.cuda", "[pytest.mark.cuda, pytest.mark.rocm]"),
            {"rocm"},
        ),
        (
            BASE.replace("cuda)]", "cuda), pytest.param(2, marks=pytest.mark.rocm)]"),
            {"rocm"},
        ),
        (
            BASE
            + "@(pytest.mark.rocm if hip else pytest.mark.cuda)\ndef test_gpu(): pass",
            {"cuda", "rocm"},
        ),
    ],
)
def test_pantheonsim_selection(tmp_path, source, expected):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    git("config", "user.name", "CI")
    git("config", "user.email", "ci@example.org")
    tests = tmp_path / "python/tests"
    tests.mkdir(parents=True)
    for version in (BASE, source):
        (tests / "test_example.py").write_text(version)
        git("add", "python/tests")
        git("commit", "-qm", "test snapshot", "--no-gpg-sign")

    outputs = subprocess.check_output(
        [sys.executable, SELECTOR, "HEAD^", "HEAD"], cwd=tmp_path, text=True
    )
    assert outputs.splitlines() == [
        f"{backend}={str(backend in expected).lower()}" for backend in ("cuda", "rocm")
    ]
