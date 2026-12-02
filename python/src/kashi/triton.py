"""Preserve PyTorch Triton launches as driver operations.

Dynamo stores Triton kernels and non-graphable constants in process-local side
tables. The driver operation keeps their indices and the launch's nested
arguments, so the original higher-order operation can launch the same kernel
when the reconstructed FX graph executes.

The importer replaces a launch with the functional ``triton_launch_functional``,
which returns the tensors the kernel writes, when nothing else can observe the
writes. ``rebuild_fx`` restores the in-place ``triton_launch`` without copies.
Other launches stay ``triton_launch``, whose writes the MLIR does not model.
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
# Returns new values for ``tensors[i]`` for each ``i`` in ``written``.
_LIB.define(
    "triton_launch_functional(Tensor[] tensors, SymInt[] integers, str template, "
    "int[] written) -> Tensor[]"
)


def _encode_launch(node):
    """Split an FX Triton launch into dynamic values and a literal template."""
    tensors = []
    integers = []

    def encode(value):
        if isinstance(value, torch.fx.Node):
            example = value.meta.get("val", value.meta.get("example_value"))
            if isinstance(example, torch.Tensor):
                # A tensor passed twice (e.g. as input and output) is one
                # operand, so writing it does not alias another operand.
                if value not in tensors:
                    tensors.append(value)
                return ["tensor", tensors.index(value)]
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


def _written_tensors(node, tensors):
    """Indices into ``tensors`` (from ``_encode_launch``) of those the kernel
    writes, found by PyTorch's analysis of the kernel. Where the analysis
    fails, PyTorch logs a warning and counts every tensor as written."""
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors

    def example(value):
        if isinstance(value, torch.fx.Node):
            return value.meta.get("val", value.meta.get("example_value"))
        return value

    kwargs = node.kwargs["kwargs"]
    names = get_mutated_tensors(
        node.kwargs["kernel_idx"],
        node.kwargs["constant_args_idx"],
        {name: example(value) for name, value in kwargs.items()},
        node.kwargs["tma_descriptor_metadata"],
    )
    return sorted({tensors.index(kwargs[name]) for name in names})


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


def _launch_functional(tensors, integers, template, written):
    """Launch on copies of the written tensors and return the copies.
    ``rebuild_fx`` restores the in-place launch instead of calling this."""
    from torch._prims_common import clone_preserve_strides

    tensors = list(tensors)
    for index in written:
        tensors[index] = clone_preserve_strides(tensors[index])
    _launch(tensors, integers, template)
    return [tensors[index] for index in written]


_LIB.impl("triton_launch_functional", _launch_functional, "CompositeExplicitAutograd")


@torch.library.register_fake("kashi::triton_launch_functional", lib=_LIB)
def _fake_launch_functional(tensors, integers, template, written):
    """New tensors with the layout of the written ones."""
    return [
        tensors[index].new_empty_strided(tensors[index].size(), tensors[index].stride())
        for index in written
    ]


@torch.library.register_fake("kashi::triton_launch", lib=_LIB)
def _fake_launch(tensors, integers, template):
    """The real launch mutates its tensor operands and has no return value."""
