"""Cross-compile fused Q/K epilogues without executing GPU kernels."""

import json
import os

import pytest
from gpu_test_utils import skip_iree_gpu_on_macos
from iree.compiler import ir
from test_embedded_iree import _check_packed_rms_norm_and_rope


def _walk(operation):
    yield operation
    for region in operation.regions:
        for block in region.blocks:
            for child in block.operations:
                yield from _walk(child.operation)


def _thread_dependent_values(function):
    """Propagate lane-index dependence through SSA values and loop arguments."""
    operations = list(_walk(function))
    dependent = set()
    changed = True
    while changed:
        changed = False
        for operation in operations:
            is_thread = operation.name.startswith("rocdl.workitem.id.") or (
                operation.name.startswith("nvvm.read.ptx.sreg.tid.")
            )
            if not is_thread and not any(v in dependent for v in operation.operands):
                continue
            values = list(operation.results)
            if operation.name in {"llvm.br", "llvm.cond_br"}:
                # Conservatively propagate incoming lane-dependent operands.
                # The bad epilogue's zero/one induction has no such input.
                for successor in operation.successors:
                    values.extend(successor.arguments)
            for value in values:
                if value not in dependent:
                    dependent.add(value)
                    changed = True
    return dependent


def _assert_distributed_epilogues(artifacts):
    """Reject a full-head scalar loop in the generated output stores."""
    with ir.Context() as context:
        flow = ir.Module.parse((artifacts / "flow.mlir").read_text(), context)
        fused = [
            operation
            for operation in _walk(flow.operation)
            if operation.name == "func.func"
            and {"tensor.extract", "math.rsqrt", "linalg.generic"}
            <= {child.name for child in _walk(operation)}
        ]
        assert len(fused) == 2, "both Q and K must retain normalization/RoPE fusion"
        dispatches = {operation.attributes["sym_name"].value for operation in fused}
        for operation in fused:
            assert not any(child.name == "scf.if" for child in _walk(operation)), (
                "a channel-conditional region prevents GPU epilogue vectorization"
            )

        manifest = json.loads((artifacts / "kernel_manifest.json").read_text())
        entries = {
            entry["entry"]
            for executable in manifest.values()
            for dispatch, entry in executable.items()
            if dispatch in dispatches
        }
        assert len(entries) == 2
        targets = ir.Module.parse(
            (artifacts / "phases" / "module.executable-targets.mlir").read_text(),
            context,
        )
        kernels = [
            operation
            for operation in _walk(targets.operation)
            if operation.name == "llvm.func"
            and operation.attributes["sym_name"].value in entries
        ]
        assert len(kernels) == 2
        for kernel in kernels:
            dependent = _thread_dependent_values(kernel)
            # AMD buffer lowering uses fat global pointers in address space 7;
            # ordinary CUDA/AMD global pointers use address space 1.
            stores = [
                operation
                for operation in _walk(kernel)
                if operation.name == "llvm.store"
                and "bf16" in str(operation.operands[0].type)
                and str(operation.operands[1].type) in {"!llvm.ptr<1>", "!llvm.ptr<7>"}
            ]
            assert stores, "the fused kernel must write its BF16 output"
            for store in stores:
                assert store.operands[1] in dependent, (
                    "BF16 output address does not depend on a thread index; "
                    "the epilogue is walking the whole head instead of a lane slice"
                )


@pytest.mark.parametrize(
    "target",
    [
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.cuda,
                pytest.mark.cuda_codegen_only,
                skip_iree_gpu_on_macos,
            ],
        ),
        pytest.param(
            "rocm",
            marks=[
                pytest.mark.rocm,
                pytest.mark.skipif(
                    os.environ.get("KASHI_TEST_ROCM_COMPILER") != "1",
                    reason="explicit ROCm-enabled compiler build required",
                ),
            ],
        ),
    ],
)
@pytest.mark.parametrize("tokens", [1, 5], ids=["decode", "prefill"])
@pytest.mark.usefixtures("isolated_dynamo")
def test_profile_qk_epilogues_distribute_output_channels(
    tmp_path, monkeypatch, target, tokens
):
    """Profile geometry must not lower to a scalar 256-channel epilogue."""
    _check_packed_rms_norm_and_rope(
        tmp_path,
        monkeypatch,
        "partial-mrope",
        target,
        tokens,
        "full-shape",
        geometry=(24, 4, 256),
        partial_rotary_dim=64,
        rocm_target="gfx942",
    )
    _assert_distributed_epilogues(tmp_path)
