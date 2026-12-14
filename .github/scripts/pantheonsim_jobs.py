"""Select PantheonSim jobs without importing the GPU test dependencies."""

import ast
import itertools
import subprocess
import sys
from pathlib import Path


def markers(expr):
    for node in ast.walk(expr):
        if (
            isinstance(node, ast.Attribute)
            and node.attr in {"cuda", "rocm"}
            and ast.unparse(node.value) == "pytest.mark"
        ):
            yield node.attr
        if isinstance(node, (ast.Name, ast.Attribute)) and ast.unparse(node) in {
            "cuda_gpu_required",
            "cuda_codegen_only",
            "gpu_test_utils.cuda_gpu_required",
            "gpu_test_utils.cuda_codegen_only",
        }:
            yield "cuda"


def case_key(value):
    # Adding a second backend to a parameter doesn't add a case for the first.
    if isinstance(value, ast.Call) and ast.unparse(value.func) == "pytest.param":
        return tuple(map(ast.dump, value.args))
    return (ast.dump(value),)


def marked_tests(scope, inherited=(), prefix=""):
    decorators = list(inherited)
    for node in scope.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "pytestmark"
            for target in node.targets
        ):
            decorators.append(node.value)

    for node in scope.body:
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            yield from marked_tests(
                node, decorators + node.decorator_list, prefix + node.name + "::"
            )
        if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) or not node.name.startswith("test"):
            continue

        # Keep parameter marks local to their case, including stacked parametrizations.
        axes = []
        shared = set()
        for expr in decorators + node.decorator_list:
            if (
                isinstance(expr, ast.Call)
                and ast.unparse(expr.func) == "pytest.mark.parametrize"
                and len(expr.args) >= 2
                and isinstance(expr.args[1], (ast.List, ast.Tuple))
            ):
                axes.append(expr.args[1].elts)
            else:
                shared.update(markers(expr))
        for case in itertools.product(*axes):
            for backend in shared.union(*(markers(value) for value in case)):
                yield backend, prefix + node.name, tuple(map(case_key, case))


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


def new_backends(base, head):
    start = git("merge-base", base, head).strip()
    changes = git(
        "diff",
        "--name-status",
        "-z",
        "--diff-filter=AM",
        "--no-renames",
        start,
        head,
        "--",
        "python/tests",
    )
    fields = iter(changes.split("\0")[:-1])
    for status, path in zip(fields, fields, strict=True):
        if not (Path(path).match("test_*.py") or Path(path).match("*_test.py")):
            continue
        before = git("show", f"{start}:{path}") if status == "M" else ""
        after = git("show", f"{head}:{path}")
        added = set(marked_tests(ast.parse(after))) - set(
            marked_tests(ast.parse(before))
        )
        for backend, _, _ in added:
            yield backend


if __name__ == "__main__":
    selected = set(new_backends(*sys.argv[1:]))
    for backend in ("cuda", "rocm"):
        print(f"{backend}={str(backend in selected).lower()}")
