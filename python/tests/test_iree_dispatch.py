"""The shared IREE dispatch ABI interprets launch geometry from MLIR."""

import pytest
from kashi.iree_dispatch import _grid


@pytest.mark.parametrize(
    ("op", "lhs", "rhs", "expected"),
    [
        ("addi", 7, 0, 7),
        ("subi", 7, 3, 4),
        ("muli", 7, 3, 21),
        ("divui", 7, 3, 2),
        ("ceildivui", 7, 3, 3),
        ("minui", 7, 3, 3),
        ("maxui", 7, 3, 7),
    ],
)
def test_workgroup_grid_arithmetic(op, lhs, rhs, expected):
    """Interpret IREE grid arithmetic without evaluating unrelated divisions."""
    body = f"""
      %result = arith.{op} %lhs, %rhs : index
      %one = arith.constant 1 : index
      hal.return %result, %one, %one : index, index, index
    """
    args = ["%device: !hal.device", "%lhs: index", "%rhs: index"]
    assert _grid(args, body, {}, [lhs, rhs], "test") == (expected, 1, 1)


@pytest.mark.parametrize(("predicate", "expected"), [("slt", 1), ("ult", 2)])
def test_workgroup_grid_comparison_uses_index_signedness(predicate, expected):
    """An all-ones index is below zero only for a signed comparison."""
    body = f"""
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %condition = arith.cmpi {predicate}, %lhs, %rhs : index
      %result = arith.select %condition, %one, %two : index
      hal.return %result, %one, %one : index, index, index
    """
    args = ["%device: !hal.device", "%lhs: index", "%rhs: index"]
    assert _grid(args, body, {}, [-1, 0], "test") == (expected, 1, 1)


@pytest.mark.parametrize("op", ["divui", "ceildivui"])
def test_workgroup_grid_rejects_zero_divisor(op):
    """An invalid divisor must not produce an incorrect launch grid."""
    body = f"%result = arith.{op} %lhs, %rhs : index"
    args = ["%device: !hal.device", "%lhs: index", "%rhs: index"]
    with pytest.raises(NotImplementedError, match="workgroup divisor 0"):
        _grid(args, body, {}, [7, 0], "test")


@pytest.mark.parametrize(
    ("op", "expressions", "expected"),
    [
        ("apply", ["(d0 + 1) * 2 - s0"], 13),
        ("apply", ["d0 floordiv s0"], 2),
        ("apply", ["d0 ceildiv s0"], 3),
        ("apply", ["d0 mod s0"], 1),
        ("apply", ["-d0 + 10"], 3),
        ("min", ["d0 + 1", "d0 ceildiv s0"], 3),
        ("max", ["d0 + 1", "d0 ceildiv s0"], 8),
    ],
)
def test_workgroup_grid_affine_expressions(op, expressions, expected):
    """Preserve affine precedence and rounding in generated launch sizes."""
    body = f"""
      %result = affine.{op} #grid(%lhs)[%rhs]
      %one = arith.constant 1 : index
      hal.return %result, %one, %one : index, index, index
    """
    args = ["%device: !hal.device", "%lhs: index", "%rhs: index"]
    maps = {"#grid": (["d0"], ["s0"], expressions)}
    assert _grid(args, body, maps, [7, 3], "test") == (expected, 1, 1)


@pytest.mark.parametrize(
    "expression", ["d0 floordiv 0", "d1 + 1", "d0 / 2", "d0 +", "(d0 + 1", "d0 1"]
)
def test_workgroup_grid_rejects_invalid_affine_expressions(expression):
    """Bad affine metadata cannot silently launch an incorrect grid."""
    body = "%result = affine.apply #grid(%lhs)"
    args = ["%device: !hal.device", "%lhs: index"]
    maps = {"#grid": (["d0"], [], [expression])}
    with pytest.raises(NotImplementedError, match="affine"):
        _grid(args, body, maps, [7], "test")


@pytest.mark.parametrize("count", [-1, 1 << 32])
def test_workgroup_grid_rejects_counts_outside_driver_range(count):
    """Reject counts that would wrap or truncate in a native launch."""
    args = ["%device: !hal.device", "%size: index"]
    body = "hal.return %size, %size, %size : index, index, index"
    with pytest.raises(NotImplementedError, match="workgroup grid"):
        _grid(args, body, {}, [count], "test")


@pytest.mark.parametrize(
    ("body", "maps", "error"),
    [
        (
            "hal.return %size, %size, %unknown : index, index, index",
            {},
            "workgroup value",
        ),
        ("%result = affine.apply #map(%size)", {}, "affine map #map"),
        (
            "%result = affine.apply #map(%size)",
            {"#map": (["d0", "d1"], [], ["d0 + d1"])},
            "affine map operands",
        ),
        ("%result = arith.constant 1 : index", {}, "without hal.return"),
    ],
    ids=["undefined-result", "undefined-map", "missing-map-operand", "missing-return"],
)
def test_workgroup_grid_rejects_incomplete_count_region(body, maps, error):
    """Malformed compiler metadata must not yield a plausible but incorrect grid."""
    args = ["%device: !hal.device", "%size: index"]
    with pytest.raises(NotImplementedError, match=error):
        _grid(args, body, maps, [1], "test")
