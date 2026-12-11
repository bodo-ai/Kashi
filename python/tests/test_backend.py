"""torch.compile integration tests for the standalone FX -> MLIR -> FX backend."""

import kashi_test_ops
import pytest
import torch
from backend_spy import BackendSpy
from fx_test_utils import assert_tree_close, call_targets
from kashi.backend import compile_fx
from torch import nn


@pytest.fixture(autouse=True)
def _reset_dynamo():
    torch._dynamo.reset()


class EmbedChunkView(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 8)
        self.qkv = nn.Linear(8, 24)
        self.o = nn.Linear(8, 8)

    def forward(self, ids):
        q, k, _v = self.qkv(self.embed(ids)).chunk(3, dim=-1)
        return self.o(q).view(2, -1), k


class Single(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 3)

    def forward(self, x):
        return self.linear(x).view(-1)


class Empty(nn.Module):
    def forward(self, x):
        return torch.empty(2, 3), x.view(-1)


CASES = {
    "embed_chunk_view": (EmbedChunkView, lambda: torch.tensor([1, 2, 3, 4])),
    "single": (Single, lambda: torch.randn(2, 4)),
    "empty": (Empty, lambda: torch.randn(2, 2)),
}

# Output leaves produced by torch.empty, whose values are arbitrary.
UNINITIALIZED_LEAVES = {"empty": {0}}


def _compile(model_cls):
    torch.manual_seed(0)
    model = model_cls()
    spy = BackendSpy()
    return model, spy, torch.compile(model, backend=spy, dynamic=False)


@pytest.mark.parametrize("case", CASES)
def test_backend_matches_eager(case):
    model_cls, make_input = CASES[case]
    model, spy, compiled = _compile(model_cls)
    x = make_input()

    actual, expected = compiled(x), model(x)

    assert len(spy.calls) == 1
    gm, fn = spy.calls[0]
    assert fn is not gm.forward
    assert isinstance(fn.__self__, torch.fx.GraphModule)
    assert fn.__self__ is not gm

    assert_tree_close(
        actual, expected, uninitialized=UNINITIALIZED_LEAVES.get(case, ())
    )


def test_reuses_compiled_graph_for_new_values():
    model, spy, compiled = _compile(Single)
    compiled(torch.randn(2, 4))
    x = torch.randn(2, 4)

    torch.testing.assert_close(compiled(x), model(x))
    assert len(spy.calls) == 1


def test_sees_parameter_updates():
    model, spy, compiled = _compile(Single)
    x = torch.randn(2, 4)
    compiled(x)
    with torch.no_grad():
        model.linear.weight.add_(1.0)

    torch.testing.assert_close(compiled(x), model(x))
    assert len(spy.calls) == 1


# --- Symbolic dimensions, custom operators and opaque inputs. ---------------


class SymbolicModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 8)
        self.linear = nn.Linear(8, 24)

    def forward(self, ids):
        q, _k, _v = self.linear(self.embed(ids)).chunk(3, dim=-1)
        return q.view(-1, 2, 4), torch.empty(ids.shape[0], 8)


def test_symbolic_dimension_reuses_compiled_graph():
    torch.manual_seed(0)
    model, spy = SymbolicModel(), BackendSpy()
    compiled = torch.compile(model, backend=spy)
    first = torch.tensor([1, 2, 3])
    torch._dynamo.mark_dynamic(first, 0)

    for ids in (first, torch.tensor([1, 2, 3, 4, 5])):
        assert_tree_close(compiled(ids), model(ids), uninitialized={1})
    assert len(spy.calls) == 1


def test_tensor_repeat_matches_eager():
    def repeat(x):
        # Exercise variadic factors, a tuple that prepends an axis, and an
        # empty result. Nonconstant input distinguishes tiling from expansion.
        return x.repeat(1, 4), x.repeat((2, 1, 2)), x.repeat(1, 0)

    x = torch.arange(6).reshape(2, 3).T
    compiled = torch.compile(repeat, backend=compile_fx, fullgraph=True)
    assert_tree_close(compiled(x), repeat(x))


def test_basic_slice_tuples_preserve_input_views():
    def model(x):
        return x[:, :2], x[::2, ..., 1:-1]

    x = torch.arange(60).reshape(3, 4, 5)
    compiled = torch.compile(model, backend=compile_fx, fullgraph=True)
    first, second = compiled(x)
    torch.testing.assert_close((first, second), model(x))

    expected = x.clone()
    expected[::2, ..., 1:-1] = -1
    second.fill_(-1)
    torch.testing.assert_close(x, expected)


def test_symbolic_integer_arithmetic_tracks_input_size():
    def model(x):
        n = x.shape[0]
        return torch.arange((n + 8) // 2), torch.arange((3 * n - 4) % 11)

    compiled = torch.compile(model, backend=compile_fx, dynamic=True, fullgraph=True)
    for size in (4, 9):
        x = torch.empty(size)
        torch.testing.assert_close(compiled(x), model(x))


def test_custom_operator_with_multiple_results():
    def model(x):
        shifted, scaled = torch.ops.kashi_test.pair(x, shift=3.0)
        return scaled - shifted, shifted

    x = torch.arange(4, dtype=torch.float32)
    compiled = torch.compile(model, backend=compile_fx, fullgraph=True)
    assert_tree_close(compiled(x), (2 * x - 3, x + 3))


def test_custom_ops_with_opaque_inputs():
    model = kashi_test_ops.OpsModel(kashi_test_ops.Tag(2.0), kashi_test_ops.Tag(3.0))
    spy = BackendSpy()
    compiled = torch.compile(model, backend=spy, fullgraph=True)
    first = torch.randn(3, 4)
    torch._dynamo.mark_dynamic(first, 0)

    for x in (first, torch.randn(5, 4)):
        out, d = compiled(x)
        torch.testing.assert_close(out, (x + 3.0).view(-1))
        torch.testing.assert_close(d, x * 2.0)
    assert len(spy.calls) == 1

    gm, fn = spy.calls[0]
    ops = torch.ops.kashi_test
    assert call_targets(gm, only={ops.scale, ops.write}) == [ops.scale, ops.write]
    assert call_targets(fn.__self__, only={ops.scale.default, ops.write.default}) == [
        ops.scale.default,
        ops.write.default,
    ]
