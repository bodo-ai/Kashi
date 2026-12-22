"""Behavioral coverage for partitioning Torch-dialect graphs at custom ops."""

from types import SimpleNamespace

import pytest
from iree.compiler import ir
from kashi import _native
from partition_test_utils import read_partition

TENSOR = "!torch.vtensor<[4],f32>"


def _parse(text):
    """Parse a standalone module using IREE's registered Torch dialect."""
    with ir.Context():
        return ir.Module.parse(text)


def _partition(source, directory, *, partition_only=False):
    """Compile a fixture and load the native partition snapshot."""
    device = None
    try:
        device = _native.compile_iree(str(source), str(directory), target="vmvx")
    except RuntimeError as error:
        # These fixtures exercise Torch interfaces that the backend may not lower.
        if not partition_only or "compile through" not in str(error):
            raise
    module, main, segments = read_partition(directory)
    return SimpleNamespace(module=module, main=main, segments=segments, device=device)


def _reject_partition(source, directory, diagnostic):
    """Require a partition-stage diagnostic without a partial snapshot."""
    with pytest.raises(NotImplementedError, match="partition"):
        _partition(source, directory)
    assert diagnostic in (directory / "iree-compile.log").read_text()
    assert not (directory / "partitioned.mlir").exists()


def _ops(block):
    """Return operations without their dialect-specific Python wrappers."""
    return [op.operation for op in block.operations]


MUTATION = """
module {
  func.func @main(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
    %one = torch.constant.int 1
    %four = torch.constant.int 4
    %dtype = torch.constant.int 6
    %none = torch.constant.none
    %device = torch.constant.device "cuda:0"
    %shape = torch.prim.ListConstruct %four : (!torch.int) -> !torch.list<int>
    %value = torch.aten.relu %x : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    %buf = torch.aten.empty.memory_format %shape, %dtype, %none, %device, %none, %none : !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.none, !torch.none -> !torch.vtensor<[4],f32>
    torch.operator "torch.test.mutate"(%buf, %value) : (!torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>) -> ()
    %sum = torch.aten.add.Tensor %buf, %value, %one : !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.int -> !torch.vtensor<[4],f32>
    return %sum : !torch.vtensor<[4],f32>
  }
}
"""


def test_mutating_boundary_keeps_wiring_and_source_allocation_device(tmp_path):
    """Custom mutations observe the entry-allocated buffer and compiled value."""
    source = _parse(MUTATION)
    before = str(source)
    result = _partition(source, tmp_path)
    assert str(source) == before
    assert result.device == "cuda:0"
    (device,) = [op for op in _ops(result.main) if op.name == "torch.constant.device"]
    assert ir.StringAttr(device.attributes["value"]).value == result.device
    assert all(
        op.name != "torch.operator"
        for block in result.segments.values()
        for op in _ops(block)
    )
    ops = _ops(result.main)
    calls = [op for op in ops if op.name == "func.call"]
    assert [[str(v.type) for v in call.results] for call in calls] == [
        [TENSOR],
        [TENSOR],
    ]
    custom = next(op for op in ops if op.name == "torch.operator")
    allocation = next(op for op in ops if op.name == "torch.aten.empty.memory_format")
    assert ops.index(calls[0]) < ops.index(custom) < ops.index(calls[1])
    assert list(custom.operands) == [allocation.results[0], calls[0].results[0]]
    assert list(calls[1].operands) == [allocation.results[0], calls[0].results[0]]
    assert list(ops[-1].operands) == [calls[1].results[0]]


@pytest.mark.parametrize(
    "dtype, output_dtype, copy, memory_format, non_blocking, placement",
    [
        ("6", "f32", "false", "%none", "false", "folded"),
        ("6", "f32", "false", "%preserve", "true", "folded"),
        ("3", "si32", "false", "%none", "false", "segment"),
        ("3", "si32", "false", "%preserve", "false", "segment"),
        ("6", "f32", "true", "%none", "false", "entry"),
        ("6", "f32", "false", "%channels_last", "false", "entry"),
        ("3", "si32", "false", "%channels_last", "false", "entry"),
        (None, "f32", "false", "%none", "false", "entry"),
    ],
    ids=[
        "identity",
        "preserve-format",
        "conversion",
        "conversion-preserve-format",
        "copy",
        "reformat",
        "conversion-reformat",
        "dynamic-dtype",
    ],
)
def test_dtype_cast_placement(
    tmp_path, dtype, output_dtype, copy, memory_format, non_blocking, placement
):
    """Distinguish removable casts, real numeric conversions, and entry work.

    Here dtype IDs 6 and 3 mean float32 and int32. A proven same-type no-copy
    cast can disappear; a real conversion stays inside the compiled segment.
    An explicit same-type copy, a requested storage reordering, or an unknown
    dtype must not be mistaken for either case. All cases retain the intended
    relationship between the surrounding relu and neg operations.
    """
    input_type = "!torch.vtensor<[1,2,2,2],f32>"
    output_type = f"!torch.vtensor<[1,2,2,2],{output_dtype}>"
    dtype_arg = ", %dtype: !torch.int" if dtype is None else ""
    dtype_def = "" if dtype is None else f"%dtype = torch.constant.int {dtype}"
    format_type = "!torch.none" if memory_format == "%none" else "!torch.int"
    source = _parse(f"""
module {{
  func.func @main(%x: {input_type}{dtype_arg}) -> {output_type} {{
    {dtype_def}
    %copy = torch.constant.bool {copy}
    %non_blocking = torch.constant.bool {non_blocking}
    %none = torch.constant.none
    %preserve = torch.constant.int 1
    %channels_last = torch.constant.int 2
    %before = torch.aten.relu %x : {input_type} -> {input_type}
    %cast = torch.aten.to.dtype %before, %dtype, %non_blocking, %copy, {memory_format}
        : {input_type}, !torch.int, !torch.bool, !torch.bool, {format_type} -> {output_type}
    %after = torch.aten.neg %cast : {output_type} -> {output_type}
    return %after : {output_type}
  }}
}}
""")
    result = _partition(source, tmp_path)
    entry = _ops(result.main)
    boundaries = [
        op.name for op in entry if op.name in {"func.call", "torch.aten.to.dtype"}
    ]
    expected = (
        ["func.call", "torch.aten.to.dtype", "func.call"]
        if placement == "entry"
        else ["func.call"]
    )
    assert boundaries == expected
    segment_ops = [op.name for block in result.segments.values() for op in _ops(block)]
    assert ("torch.aten.to.dtype" in segment_ops) == (placement == "segment")


def test_shared_constant_and_same_typed_live_results(tmp_path):
    source = _parse(f"""
module {{
  func.func @main(%x: {TENSOR}) -> ({TENSOR}, {TENSOR}, {TENSOR}) {{
    %one = torch.constant.int 1
    %a = torch.aten.relu %x : {TENSOR} -> {TENSOR}
    %b = torch.aten.add.Tensor %a, %x, %one : {TENSOR}, {TENSOR}, !torch.int -> {TENSOR}
    %c = torch.operator "torch.test.inspect"(%b, %one) : ({TENSOR}, !torch.int) -> {TENSOR}
    %d = torch.aten.add.Tensor %c, %a, %one : {TENSOR}, {TENSOR}, !torch.int -> {TENSOR}
    return %d, %a, %d : {TENSOR}, {TENSOR}, {TENSOR}
  }}
}}
""")
    result = _partition(source, tmp_path)
    one, first, custom, second, ret = _ops(result.main)
    assert one.name == "torch.constant.int"
    assert custom.name == "torch.operator"
    assert list(first.operands) == list(result.main.arguments)
    body = _ops(result.segments["segment_0"])
    relu, add = [op for op in body if op.name.startswith("torch.aten.")]
    assert relu.name == "torch.aten.relu"
    returned = body[-1]
    assert list(returned.operands) == [relu.results[0], add.results[0]]
    a, b = first.results
    assert list(custom.operands) == [b, one.results[0]]
    assert list(second.operands) == [custom.results[0], a]
    assert list(ret.operands) == [second.results[0], a, second.results[0]]
    for block in result.segments.values():
        (add,) = [op for op in _ops(block) if op.name == "torch.aten.add.Tensor"]
        constant = add.operands[2].owner
        assert constant.name == "torch.constant.int"
        assert ir.IntegerAttr(constant.attributes["value"]).value == 1


def test_split_view_mutation_retains_original_base(tmp_path):
    """A mutating custom op must receive a view of the original input storage."""
    source = _parse("""
module {
  func.func @main(%x: !torch.vtensor<[6,4],f32>) -> (!torch.vtensor<[6,4],f32>, !torch.vtensor<[6,2],f32>) {
    %two = torch.constant.int 2
    %dim = torch.constant.int -1
    %sections = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %pieces = torch.aten.split_with_sizes %x, %sections, %dim : !torch.vtensor<[6,4],f32>, !torch.list<int>, !torch.int -> !torch.list<vtensor>
    %left, %right = torch.prim.ListUnpack %pieces : !torch.list<vtensor> -> !torch.vtensor<[6,2],f32>, !torch.vtensor<[6,2],f32>
    torch.operator "torch.test.increment"(%left) : (!torch.vtensor<[6,2],f32>) -> ()
    return %x, %left : !torch.vtensor<[6,4],f32>, !torch.vtensor<[6,2],f32>
  }
}
""")
    result = _partition(source, tmp_path, partition_only=True)
    block = result.main
    ops = _ops(block)
    split = next(op for op in ops if op.name == "torch.aten.split_with_sizes")
    unpack = next(op for op in ops if op.name == "torch.prim.ListUnpack")
    custom = next(op for op in ops if op.name == "torch.operator")
    assert split.operands[0] == block.arguments[0]
    assert unpack.operands[0] == split.results[0]
    assert custom.operands[0] == unpack.results[0]
    assert list(ops[-1].operands) == [block.arguments[0], unpack.results[0]]


def test_tensor_list_keeps_input_aliases_at_boundary(tmp_path):
    """A returned tensor list must retain its elements' original identities."""
    source = _parse("""
module {
  func.func @main(%x: !torch.vtensor<[4],f32>, %y: !torch.vtensor<[4],f32>) -> !torch.list<vtensor> {
    %items = torch.prim.ListConstruct %x, %y : (!torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>) -> !torch.list<vtensor>
    return %items : !torch.list<vtensor>
  }
}
""")
    result = _partition(source, tmp_path, partition_only=True)
    block = result.main
    ops = _ops(block)
    construct = next(op for op in ops if op.name == "torch.prim.ListConstruct")
    assert list(construct.operands) == list(block.arguments)
    assert ops[-1].operands[0] == construct.results[0]


def test_multiple_and_adjacent_boundaries_keep_order_and_value_identity(tmp_path):
    """Consecutive mutations must not be coalesced or reordered."""
    source = _parse("""
module {
  func.func @main(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
    %a = torch.aten.relu %x : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    torch.operator "torch.test.first"(%a) : (!torch.vtensor<[4],f32>) -> ()
    torch.operator "torch.test.second"(%a) : (!torch.vtensor<[4],f32>) -> ()
    %b = torch.aten.neg %a : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    torch.operator "torch.test.third"(%b) : (!torch.vtensor<[4],f32>) -> ()
    return %b : !torch.vtensor<[4],f32>
  }
}
""")
    result = _partition(source, tmp_path)
    ops = [op for op in _ops(result.main) if op.name != "func.return"]
    assert [op.name for op in ops] == [
        "func.call",
        "torch.operator",
        "torch.operator",
        "func.call",
        "torch.operator",
    ]
    assert [ir.StringAttr(ops[i].attributes["name"]).value for i in (1, 2, 4)] == [
        "torch.test.first",
        "torch.test.second",
        "torch.test.third",
    ]
    assert (
        ops[1].operands[0]
        == ops[2].operands[0]
        == ops[3].operands[0]
        == ops[0].results[0]
    )
    assert ops[4].operands[0] == ops[3].results[0]


def test_dynamic_int_and_list_cross_segment_boundaries(tmp_path):
    """Runtime shape values must not be treated as cloneable constants."""
    source = _parse("""
module {
  func.func @main(%x: !torch.vtensor<[4],f32>, %dim: !torch.int) -> !torch.vtensor<[4],f32> {
    %size = torch.aten.size.int %x, %dim : !torch.vtensor<[4],f32>, !torch.int -> !torch.int
    %shape = torch.prim.ListConstruct %size : (!torch.int) -> !torch.list<int>
    torch.operator "torch.test.barrier"(%size, %shape) : (!torch.int, !torch.list<int>) -> ()
    %out = torch.aten.view %x, %shape : !torch.vtensor<[4],f32>, !torch.list<int> -> !torch.vtensor<[4],f32>
    return %out : !torch.vtensor<[4],f32>
  }
}
""")
    result = _partition(source, tmp_path, partition_only=True)
    block = result.main
    ops = _ops(block)
    size = next(op for op in ops if op.name == "torch.aten.size.int")
    shape = next(op for op in ops if op.name == "torch.prim.ListConstruct")
    barrier = next(op for op in ops if op.name == "torch.operator")
    view = next(op for op in ops if op.name == "torch.aten.view")
    assert list(size.operands) == list(block.arguments)
    assert shape.operands[0] == size.results[0]
    assert list(barrier.operands) == [size.results[0], shape.results[0]]
    assert view.operands[1] == shape.results[0]
    assert ops[-1].operands[0] == view.results[0]


@pytest.mark.parametrize("kind", ["inverse", "escaping", "wrong_extent", "unproven"])
def test_inverse_views_across_entry_boundary(tmp_path, kind):
    """Bypass flatten/unflatten only when it restores the original indexing.

    Both views must infer the same unknown first dimension from the element
    count; matching '?' types alone is not proof. Keep unproven layouts and
    returned views whose separate tensor metadata the caller can observe.
    Removing a valid pair must not remove the intervening opaque entry call.
    """
    tensor = "!torch.vtensor<[?,2,4],f32>"
    flat = "!torch.vtensor<[?,8],f32>"
    batch = "%one" if kind == "wrong_extent" else "%infer"
    layout = "" if kind == "unproven" else " {kashi.dense_view}"
    returned = "%restored" if kind == "escaping" else "%out"
    source = _parse(f"""
module {{
  func.func @main(%x: {tensor}) -> {tensor} {{
    %base = torch.aten.neg %x : {tensor} -> {tensor}
    %infer = torch.constant.int -1
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %four = torch.constant.int 4
    %eight = torch.constant.int 8
    %flat_shape = torch.prim.ListConstruct %infer, %eight : (!torch.int, !torch.int) -> !torch.list<int>
    %flat = torch.aten.view %base, %flat_shape{layout} : {tensor}, !torch.list<int> -> {flat}
    torch.operator "torch.test.barrier"() : () -> ()
    %shape = torch.prim.ListConstruct {batch}, %two, %four : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %restored = torch.aten.view %flat, %shape{layout} : {flat}, !torch.list<int> -> {tensor}
    %out = torch.aten.neg %restored : {tensor} -> {tensor}
    return {returned} : {tensor}
  }}
}}
""")
    result = _partition(source, tmp_path, partition_only=True)
    ops = _ops(result.main)
    first, second = [op for op in ops if op.name == "func.call"]
    if kind == "inverse":
        assert second.operands[0] == first.results[0]
    else:
        assert second.operands[0] != first.results[0]
        if kind == "escaping":
            assert ops[-1].operands[0].owner.name == "torch.aten.view"


def test_dense_view_with_runtime_shape_stays_in_entry(tmp_path):
    """Contiguous storage does not make an arbitrary runtime shape compilable.

    The layout marker says how data occupies memory, not which dimensions a
    caller will request. This lowering needs constant shape parameters, so the
    entry must retain a view whose shape list is a function argument.
    """
    source = _parse("""
module {
  func.func @main(%x: !torch.vtensor<[4],f32>, %shape: !torch.list<int>) -> !torch.vtensor<[?,?],f32> {
    %base = torch.aten.neg %x : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    %view = torch.aten.view %base, %shape {kashi.dense_view} : !torch.vtensor<[4],f32>, !torch.list<int> -> !torch.vtensor<[?,?],f32>
    %out = torch.aten.neg %view : !torch.vtensor<[?,?],f32> -> !torch.vtensor<[?,?],f32>
    return %out : !torch.vtensor<[?,?],f32>
  }
}
""")
    result = _partition(source, tmp_path)
    first, view, second, returned = _ops(result.main)
    assert view.name == "torch.aten.view"
    assert view.operands[0] == first.results[0]
    assert second.operands[0] == view.results[0]
    assert returned.operands[0] == second.results[0]


def test_unsupported_crossing_is_reported_without_invalid_entry(tmp_path):
    """An unsupported float live-out cannot silently disappear from the entry."""
    source = _parse("""
module {
  func.func @main(%x: !torch.vtensor<[],f32>) -> !torch.vtensor<[],f32> {
    %f = torch.aten.Float.Tensor %x : !torch.vtensor<[],f32> -> !torch.float
    torch.operator "torch.test.scalar"(%f) : (!torch.float) -> ()
    return %x : !torch.vtensor<[],f32>
  }
}
""")
    _reject_partition(
        source, tmp_path, "unsupported live-out for segment_0: '!torch.float'"
    )


def test_rejects_non_main_entry(tmp_path):
    """A different function is never silently partitioned as main."""
    source = _parse("module { func.func @other() { return } }")
    _reject_partition(source, tmp_path, "func.func @main")


def test_custom_result_becomes_later_segment_input(tmp_path):
    """Custom result SSA values feed the following compiled call unchanged."""
    source = _parse("""
module {
  func.func @main(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
    %custom = torch.operator "torch.test.produce"(%x) : (!torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32>
    %result = torch.aten.neg %custom : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    return %result : !torch.vtensor<[4],f32>
  }
}
""")
    result = _partition(source, tmp_path)
    custom, call, ret = _ops(result.main)
    assert custom.name == "torch.operator" and call.name == "func.call"
    assert call.operands[0] == custom.results[0]
    assert ret.operands[0] == call.results[0]


def test_unsupported_live_out_is_reported_even_when_later_segment_uses_it(tmp_path):
    """Unsupported SSA values do not disappear when also used by a later run."""
    source = _parse("""
module {
  func.func @main(%x: !torch.vtensor<[],f32>) -> !torch.list<float> {
    %f = torch.aten.Float.Tensor %x : !torch.vtensor<[],f32> -> !torch.float
    torch.operator "torch.test.barrier"(%x) : (!torch.vtensor<[],f32>) -> ()
    %list = torch.prim.ListConstruct %f : (!torch.float) -> !torch.list<float>
    return %list : !torch.list<float>
  }
}
""")
    _reject_partition(
        source, tmp_path, "unsupported live-out for segment_0: '!torch.float'"
    )


def test_unsupported_live_in_is_rejected(tmp_path):
    """An unsupported external segment input must not reach IREE silently."""
    source = _parse("""
module {
  func.func @main(%x: !torch.vtensor<[4],f32>, %f: !torch.float) -> !torch.vtensor<[4],f32> {
    %one = torch.constant.int 1
    %out = torch.aten.add.Scalar %x, %f, %one : !torch.vtensor<[4],f32>, !torch.float, !torch.int -> !torch.vtensor<[4],f32>
    return %out : !torch.vtensor<[4],f32>
  }
}
""")
    _reject_partition(
        source, tmp_path, "unsupported live-in for segment_0: '!torch.float'"
    )


def test_cpu_device_is_reported_without_rewriting(tmp_path):
    """The returned device describes CPU graphs too, not just CUDA graphs."""
    result = _partition(_parse(MUTATION.replace("cuda:0", "cpu")), tmp_path)
    assert result.device == "cpu"
    (device,) = [op for op in _ops(result.main) if op.name == "torch.constant.device"]
    assert ir.StringAttr(device.attributes["value"]).value == result.device


def test_multiple_source_devices_are_rejected(tmp_path):
    """A single device field cannot faithfully describe a mixed-device graph."""
    source = _parse(
        MUTATION.replace(
            '%device = torch.constant.device "cuda:0"',
            '%device = torch.constant.device "cuda:0"\n    %cpu = torch.constant.device "cpu"',
        )
    )
    _reject_partition(source, tmp_path, "multiple source devices")


def test_dynamic_list_argument_is_forwarded_to_each_user(tmp_path):
    """An input list remains the same SSA value at the custom call and view."""
    source = _parse("""
module {
  func.func @main(%x: !torch.vtensor<[4],f32>, %shape: !torch.list<int>) -> !torch.vtensor<[4],f32> {
    torch.operator "torch.test.inspect_shape"(%shape) : (!torch.list<int>) -> ()
    %out = torch.aten.view %x, %shape : !torch.vtensor<[4],f32>, !torch.list<int> -> !torch.vtensor<[4],f32>
    return %out : !torch.vtensor<[4],f32>
  }
}
""")
    result = _partition(source, tmp_path, partition_only=True)
    block = result.main
    custom, view, returned = _ops(block)
    assert custom.name == "torch.operator" and view.name == "torch.aten.view"
    assert custom.operands[0] == block.arguments[1]
    assert list(view.operands) == list(block.arguments)
    assert returned.operands[0] == view.results[0]
