"""Keep schema-proven fresh calls distinct from real mutation and alias observers."""

import json

import pytest
import torch
from iree.compiler import ir
from kashi import _native
from kashi.importer import import_fx

_LIB = torch.library.Library("kashi_opaque_effects", "FRAGMENT")
_LIB.define("read(Tensor value) -> Tensor")
_LIB.define("mutate(Tensor(a!) value) -> ()")
_LIB.define("alias(Tensor(a) value) -> Tensor(a)")
_LIB.define("write(Tensor source, *, Tensor(a!) out, Tensor weight) -> ()")

_READ_CASES = (
    "readonly",
    "unknown",
    "missing-mutable",
    "missing-fresh",
    "negative-index",
    "out-of-range-index",
    "malformed-indices",
    "container-result",
    "any-result",
    "fresh-buffer",
)


def _read(value):
    return value.float() + 3.0


def _mutate(value):
    value.add_(1.0)


def _alias(value):
    return value.view_as(value)


def _write(source, *, out, weight):
    out.copy_(source + weight.float())


for _name, _implementation in (
    ("read", _read),
    ("mutate", _mutate),
    ("alias", _alias),
    ("write", _write),
):
    _LIB.impl(_name, _implementation, "CPU")
torch.library.register_fake(
    "kashi_opaque_effects::read",
    lambda value: torch.empty_like(value, dtype=torch.float32),
    lib=_LIB,
)
torch.library.register_fake(
    "kashi_opaque_effects::mutate", lambda value: None, lib=_LIB
)
torch.library.register_fake(
    "kashi_opaque_effects::alias", lambda value: value.view_as(value), lib=_LIB
)
torch.library.register_fake(
    "kashi_opaque_effects::write", lambda source, *, out, weight: None, lib=_LIB
)


def _capture_normalization(case):
    """Execute real CPU effects, then import the same graph for native pass checks."""
    records = []

    def capture(graph, _inputs):
        records.append(graph)
        return graph.forward

    def model(x, weight, other, positions, partners, cache, negative):
        wide = x.float()
        inverse = torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + 1e-6)
        normalized = (wide * inverse * (weight.float() + 1.0)).to(torch.bfloat16)
        if case in _READ_CASES:
            observed = torch.ops.kashi_opaque_effects.read(weight)
            if case == "fresh-buffer":
                buffer = torch.empty_like(observed)
                # Keyword-only operand order must still identify just out.
                torch.ops.kashi_opaque_effects.write(
                    observed, out=buffer, weight=weight
                )
                observed = buffer
        elif case in ("alias-result", "alias-mutation"):
            observed = torch.ops.kashi_opaque_effects.alias(weight)
            if case == "alias-mutation":
                torch.ops.kashi_opaque_effects.mutate(observed)
        else:
            observed = weight
            if case in ("input", "input-view"):
                mutated = x.view(2, 4) if case == "input-view" else x
            elif case in ("weight", "weight-view"):
                mutated = weight.view(1, 4) if case == "weight-view" else weight
            else:
                mutated = other
            torch.ops.kashi_opaque_effects.mutate(mutated)
        # The dynamic lookup cuts the driver between norm and rotary. A real
        # observer must prevent moving the norm across it; fresh calls must not.
        factors = cache[positions].view(-1, 1, 4)
        partner = torch.ops.aten.index_select.default(normalized, -1, partners)
        direct = normalized * factors
        cross = partner * factors
        return direct + torch.where(
            negative, torch.ops.aten.neg.default(cross), cross
        ), observed

    x = torch.tensor([[[0.5, -1.0, 1.5, 2.0], [-2.0, 0.75, 1.0, -0.5]]]).bfloat16()
    weight = torch.tensor([-0.5, 0.25, 0.75, -0.25]).bfloat16()
    original_x, original_weight = x.clone(), weight.clone()
    other = x.view_as(x) if case == "argument-alias" else torch.zeros_like(x)
    positions = torch.tensor([1])
    partners = torch.tensor([2, 3, 0, 1])
    cache = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.25, 0.5, 0.75, 1.0]]).bfloat16()
    negative = torch.tensor([True, True, False, False])
    actual, observed = torch.compile(model, backend=capture, fullgraph=True)(
        x, weight, other, positions, partners, cache, negative
    )
    # Use the pre-mutation inputs and an independent division/sum RMS recipe.
    wide = original_x.float()
    unit = wide / torch.sqrt((wide * wide).sum(-1, keepdim=True) / 4 + 1e-6)
    heads = (unit * (original_weight.float() + 1.0)).bfloat16()
    direct = heads * cache[1]
    cross = torch.cat((heads[..., 2:], heads[..., :2]), -1) * cache[1]
    expected = direct + torch.cat((-cross[..., :2], cross[..., 2:]), -1)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    mutated_x = case in ("input", "input-view", "argument-alias")
    mutated_weight = case in ("weight", "weight-view", "alias-mutation")
    torch.testing.assert_close(x, original_x + int(mutated_x), rtol=0, atol=0)
    torch.testing.assert_close(
        weight, original_weight + int(mutated_weight), rtol=0, atol=0
    )
    if case in ("alias-result", "alias-mutation"):
        assert observed.data_ptr() == weight.data_ptr()
    elif case in _READ_CASES:
        expected_read = original_weight.float() + 3.0
        if case == "fresh-buffer":
            expected_read = expected_read + original_weight.float()
        torch.testing.assert_close(observed, expected_read, rtol=0, atol=0)
    (graph,) = records
    return import_fx(graph)


@pytest.mark.parametrize(
    "case,expected_sinking",
    [
        ("readonly", 1),
        ("fresh-buffer", 1),
        ("input", 0),
        ("weight", 0),
        ("input-view", 0),
        ("weight-view", 0),
        ("argument-alias", 0),
        ("unknown", 0),
        ("missing-mutable", 0),
        ("missing-fresh", 0),
        ("negative-index", 0),
        ("out-of-range-index", 0),
        ("malformed-indices", 0),
        ("container-result", 0),
        ("any-result", 0),
        ("alias-result", 0),
        ("alias-mutation", 0),
    ],
)
@pytest.mark.usefixtures("isolated_dynamo")
def test_opaque_schema_effects_preserve_normalization_safety(
    tmp_path, case, expected_sinking
):
    """Relax only fresh read/output calls, never mutations or missing alias proof."""
    imported = _capture_normalization(case)
    with imported.module.operation.context:
        main = next(
            op
            for op in imported.module.body.operations
            if ir.StringAttr(op.attributes["sym_name"]).value == "main"
        )
        opaque = [
            op.operation
            for op in main.regions[0].blocks[0].operations
            if op.operation.name == "torch.operator"
        ]
        if case in _READ_CASES and case not in ("readonly", "fresh-buffer"):
            (reader,) = opaque
            # Native/legacy callers may omit or corrupt the importer contract;
            # none of these forms licenses fresh tensor/scalar alias reasoning.
            if case in ("unknown", "missing-mutable"):
                del reader.attributes["kashi.schema_mutable_operands"]
            if case in ("unknown", "missing-fresh"):
                del reader.attributes["kashi.schema_fresh_results"]
            if case in ("negative-index", "out-of-range-index"):
                reader.attributes["kashi.schema_mutable_operands"] = (
                    ir.DenseI64ArrayAttr.get(
                        [-1 if case == "negative-index" else len(reader.operands)]
                    )
                )
            elif case == "malformed-indices":
                reader.attributes["kashi.schema_mutable_operands"] = ir.StringAttr.get(
                    "0"
                )
            elif case in ("container-result", "any-result"):
                result_type = (
                    "!torch.list<vtensor>"
                    if case == "container-result"
                    else "!torch.any"
                )
                with ir.InsertionPoint(reader):
                    ir.Operation.create(
                        "torch.operator",
                        operands=[reader.operands[0]],
                        results=[ir.Type.parse(result_type)],
                        attributes={
                            "name": ir.StringAttr.get("torch.test.container"),
                            "kashi.schema_mutable_operands": ir.DenseI64ArrayAttr.get(
                                []
                            ),
                            "kashi.schema_fresh_results": ir.UnitAttr.get(),
                        },
                        loc=ir.Location.unknown(),
                    )
        elif case == "fresh-buffer":
            writer = next(
                op
                for op in opaque
                if ir.StringAttr(op.attributes["name"]).value.endswith(".write")
            )
            assert list(
                ir.DenseI64ArrayAttr(writer.attributes["kashi.schema_mutable_operands"])
            ) == [1]
            assert "kashi.schema_fresh_results" in writer.attributes
            assert not writer.results
        _native.compile_iree(
            imported.module.operation.get_asm(enable_debug_info=True),
            str(tmp_path),
            target="llvm-cpu",
            collect_optimization_counts=True,
        )
    counts = json.loads((tmp_path / "optimization-counts.json").read_text())
    assert counts["kashi-sink-rotary-normalization"] == expected_sinking
