"""Register CPU-backed opaque effects shared by packed-attention regressions."""

import torch

# Match FP8's fresh weight-dependent result and GDN's output-only mutation
# without requiring their GPU kernels for the local packed-attention regression.
_PACKED_EFFECTS = torch.library.Library("kashi_packed_effects", "FRAGMENT")
_PACKED_EFFECTS.define("read_weights(Tensor qw, Tensor kw) -> Tensor")
_PACKED_EFFECTS.define("write(Tensor source, Tensor weight, Tensor(a!) out) -> ()")


def _read_packed_weights(qw, kw):
    return qw.float() + 2.0 * kw.float()


def _write_packed_output(source, weight, out):
    out.copy_(weight + source.float().sum(0)[: weight.numel()])


_PACKED_EFFECTS.impl("read_weights", _read_packed_weights, "CPU")
_PACKED_EFFECTS.impl("write", _write_packed_output, "CPU")
torch.library.register_fake(
    "kashi_packed_effects::read_weights",
    lambda qw, kw: torch.empty_like(qw, dtype=torch.float32),
    lib=_PACKED_EFFECTS,
)
torch.library.register_fake(
    "kashi_packed_effects::write", lambda source, weight, out: None, lib=_PACKED_EFFECTS
)
