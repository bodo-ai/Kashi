"""Interpret shared IREE launch metadata from Flow, Stream, and HAL."""

import pytest
from kashi.iree_dispatch import _grid, _offset_constants


@pytest.mark.parametrize(
    ("assumption", "offset", "payload"),
    [
        (
            "%pair:2 = util.assume.int %offset<udiv = 16>, %size<umin = 0> : index, index",
            "%pair#0",
            "%pair#1",
        ),
        (
            """%pair:2 = util.assume.int
          %offset[<udiv = 16>, <udiv = 32>],
          %size<umin = 0>
          : index, index""",
            "%pair#0",
            "%pair#1",
        ),
        ("%assumed = util.assume.int %offset[] : index", "%assumed", "%size"),
        ("%assumed = util.assume.int %offset<udiv = 16> : index", "%assumed", "%size"),
    ],
    ids=["single-case", "case-list", "empty-list", "single-result"],
)
def test_stream_assumptions_preserve_offset_and_payload_roles(
    assumption, offset, payload
):
    """Reset an independent buffer's byte offset without changing its extent.

    IREE's util.assume.int forwards values while attaching compiler promises;
    it can forward both an allocation offset and a tensor element count in
    one operation. Only the offset becomes zero when Kashi allocates the output
    separately. Zeroing the count too would change the tensor shape and the
    number of GPU thread groups launched.
    """
    body = f"""
      %offset = arith.index_castui %arg1 : i32 to index
      %size = arith.index_castui %arg2 : i32 to index
      {assumption}
      %out = stream.binding.subspan %arg0[{offset}] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?xf32>>{{{payload}}}
      %workload = iree_tensor_ext.dispatch.workload.ordinal {payload}, 0 : index
      return
    """
    binding_args, constant_indices = {0}, {1: 0, 2: 1}
    assert _offset_constants(body, binding_args, constant_indices, "test") == {0}

    invalid = body.replace(f"ordinal {payload}", f"ordinal {offset}")
    with pytest.raises(
        NotImplementedError, match="stream offset also used in computation"
    ):
        _offset_constants(invalid, binding_args, constant_indices, "test")


def test_stream_multi_result_payload_operation():
    """A fused kernel with several outputs still yields its offset constants.

    Decomposed vllm.mrope fuses into one linalg.generic producing both the
    selected positions and the gathered cos/sin values. Its results are
    computation, so a constant feeding it must not be treated as an offset.
    """
    body = """
      %offset = arith.index_castui %arg2 : i32 to index
      %size = arith.index_castui %arg3 : i32 to index
      %in = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<?xi64>>{%size}
      %out = stream.binding.subspan %arg1[%offset] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?xi64>>{%size}
      %src = iree_tensor_ext.dispatch.tensor.load %in, offsets = [0], sizes = [%size], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?xi64>>{%size} -> tensor<?xi64>
      %e0 = tensor.empty(%size) : tensor<?xi64>
      %e1 = tensor.empty(%size) : tensor<?xi64>
      %r:2 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%src : tensor<?xi64>) outs(%e0, %e1 : tensor<?xi64>, tensor<?xi64>) {
      ^bb0(%a: i64, %b: i64, %c: i64):
        linalg.yield %a, %a : i64, i64
      } -> (tensor<?xi64>, tensor<?xi64>)
      iree_tensor_ext.dispatch.tensor.store %r#0, %out, offsets = [0], sizes = [%size], strides = [1] : tensor<?xi64> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?xi64>>{%size}
      iree_tensor_ext.dispatch.tensor.store %r#1, %out, offsets = [0], sizes = [%size], strides = [1] : tensor<?xi64> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?xi64>>{%size}
      return
    """
    body = "%c0 = arith.constant 0 : index\n" + body
    binding_args, constant_indices = {0, 1}, {2: 0, 3: 1}
    assert _offset_constants(body, binding_args, constant_indices, "test") == {0}

    shared = body.replace("ins(%src ", "ins(%offset ")
    with pytest.raises(NotImplementedError, match="stream offset also used"):
        _offset_constants(shared, binding_args, constant_indices, "test")


@pytest.mark.parametrize(
    ("op", "lhs", "rhs", "flags", "expected"),
    [
        ("addi", 7, 0, "", 7),
        ("subi", 7, 3, "", 4),
        ("muli", 7, 3, "", 21),
        ("muli", 7, 3, " overflow<nsw, nuw>", 21),
        ("divui", 7, 3, "", 2),
        ("ceildivui", 7, 3, "", 3),
        ("minui", 7, 3, "", 3),
        ("maxui", 7, 3, "", 7),
    ],
)
def test_workgroup_grid_arithmetic(op, lhs, rhs, flags, expected):
    """Interpret IREE grid arithmetic without evaluating unrelated divisions."""
    body = f"""
      %result = arith.{op} %lhs, %rhs{flags} : index
      %one = arith.constant 1 : index
      hal.return %result, %one, %one : index, index, index
    """
    args = ["%device: !hal.device", "%lhs: index", "%rhs: index"]
    assert _grid(args, body, {}, [lhs, rhs], "test") == (expected, 1, 1)


@pytest.mark.parametrize("flags", ["nsw", "nuw", "nsw, nuw"])
def test_workgroup_grid_arithmetic_with_overflow_flags(flags):
    """Signed/unsigned no-overflow promises must not change valid launch counts.

    nsw and nuw mean the result fits the corresponding integer representation.
    For the valid input here, multiplying by two still launches fourteen
    workgroups, the GPU's groups of threads, regardless of those annotations.
    """
    body = f"""
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %result = arith.muli %size, %two overflow<{flags}> : index
      hal.return %result, %one, %one : index, index, index
    """
    args = ["%device: !hal.device", "%size: index"]
    assert _grid(args, body, {}, [7], "test") == (14, 1, 1)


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


@pytest.mark.parametrize(
    ("assume", "offset", "workload"),
    [
        ("%2 = util.assume.int %0[<umin = 0>, <udiv = 64>] : index", "%2", "%1"),
        (
            """%2:3 = util.assume.int
              %1[],
              %0[<umin = 0>, <udiv = 64>],
              %1<umin = 1, umax = 64>
            : index, index, index""",
            "%2#1",
            "%2#2",
        ),
    ],
    ids=["single-result", "grouped-results"],
)
def test_stream_assumptions_preserve_offset_and_workload(assume, offset, workload):
    """Zero only the allocation offset even when IREE attaches assumptions."""
    body = f"""
      %0 = arith.index_castui %arg0 : i32 to index
      %1 = arith.index_castui %arg2 : i32 to index
      {assume}
      %3 = iree_tensor_ext.dispatch.workload.ordinal {workload}, 0 : index
      %4 = stream.binding.subspan %arg1[{offset}] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?xbf16>>{{%3}}
      return
    """
    binding_args, constant_indices = {1, 3}, {0: 0, 2: 1}
    assert _offset_constants(body, binding_args, constant_indices, "entry") == {0}

    # If the same constant also drives the launch workload, it cannot be zeroed.
    shared = body.replace(f"workload.ordinal {workload}", f"workload.ordinal {offset}")
    with pytest.raises(NotImplementedError, match="stream offset also used"):
        _offset_constants(shared, binding_args, constant_indices, "entry")
