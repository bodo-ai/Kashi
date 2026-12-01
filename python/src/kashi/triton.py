"""Preserve PyTorch Triton launches as mutating driver operations.

Dynamo stores Triton kernels and non-graphable constants in process-local side
tables. The driver operation keeps their indices and the launch's nested
arguments, so the original higher-order operation can launch the same kernel
when the reconstructed FX graph executes.
"""

import json
from functools import lru_cache

import torch

_LIB = torch.library.Library("kashi", "FRAGMENT")
# The kernel may write any tensor operand. Conservatively marking the entire
# list mutable keeps those writes ordered across MLIR partition boundaries.
_LIB.define(
    "triton_launch(Tensor(a!)[] tensors, SymInt[] integers, str template) -> ()"
)


def _encode_launch(node):
    """Split an FX Triton launch into dynamic values and a literal template."""
    tensors = []
    integers = []

    def encode(value):
        if isinstance(value, torch.fx.Node):
            example = value.meta.get("val", value.meta.get("example_value"))
            if isinstance(example, torch.Tensor):
                index = len(tensors)
                tensors.append(value)
                return ["tensor", index]
            if isinstance(example, (int, torch.SymInt)) and not isinstance(
                example, bool
            ):
                index = len(integers)
                integers.append(value)
                return ["integer", index]
            raise NotImplementedError(
                f"Unsupported Triton launch operand {value.name}: {type(example).__name__}"
            )
        if isinstance(value, dict):
            return ["dict", [[key, encode(item)] for key, item in value.items()]]
        if isinstance(value, tuple):
            return ["tuple", [encode(item) for item in value]]
        if isinstance(value, list):
            return ["list", [encode(item) for item in value]]
        if value is None or isinstance(value, (str, int, float, bool)):
            return ["literal", value]
        raise NotImplementedError(f"Unsupported Triton launch constant: {value!r}")

    if node.args:
        raise NotImplementedError(
            f"Unsupported positional Triton launch: {node.format_node()}"
        )
    return (
        tensors,
        integers,
        json.dumps(encode(dict(node.kwargs)), separators=(",", ":")),
    )


@lru_cache(maxsize=256)
def _parse_template(template):
    """Parse each static launch structure only once per process."""
    return json.loads(template)


def _launch(tensors, integers, template):
    """Replay the original Triton higher-order operation with current inputs."""

    def decode(value):
        kind, payload = value
        if kind == "tensor":
            return tensors[payload]
        if kind == "integer":
            return integers[payload]
        if kind == "dict":
            return {key: decode(item) for key, item in payload}
        if kind == "tuple":
            return tuple(decode(item) for item in payload)
        if kind == "list":
            return [decode(item) for item in payload]
        if kind == "literal":
            return payload
        raise ValueError(f"Unknown Triton launch template kind: {kind}")

    torch.ops.higher_order.triton_kernel_wrapper_mutation(
        **decode(_parse_template(template))
    )


_LIB.impl("triton_launch", _launch, "CompositeExplicitAutograd")


@torch.library.register_fake("kashi::triton_launch", lib=_LIB)
def _fake_launch(tensors, integers, template):
    """The real launch mutates its tensor operands and has no return value."""
