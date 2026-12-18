"""Exercise bounded full-vocabulary comparisons without starting a vLLM engine."""

import pytest
import torch
from vllm_test_utils import GenerationResult, assert_outputs_match


def test_full_vocabulary_scores_within_bounds_match():
    """Small distribution changes pass even when scores are not identical."""
    expected = GenerationResult(
        token_counts=(1, 1),
        logprobs=(torch.tensor([[0.2, 0.5, 0.3], [0.25, 0.5, 0.25]]).log(),),
    )
    actual = GenerationResult(
        token_counts=(1, 1),
        logprobs=(
            torch.tensor([[0.20001, 0.5, 0.29999], [0.24999, 0.5, 0.25001]]).log(),
        ),
    )

    assert_outputs_match(actual, expected, num_prompts=2, max_tokens=1)


def test_out_of_bounds_nonselected_vocabulary_scores_fail():
    """An unchanged forced-token score must not hide errors in other classes."""
    expected = GenerationResult(
        token_counts=(1,), logprobs=(torch.tensor([[0.2, 0.5, 0.3]]).log(),)
    )
    actual = GenerationResult(
        token_counts=(1,), logprobs=(torch.tensor([[0.1, 0.5, 0.4]]).log(),)
    )

    with pytest.raises(AssertionError):
        assert_outputs_match(actual, expected)


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("invalid_side", ["actual", "expected", "both"])
def test_nonfinite_vocabulary_scores_fail(nonfinite, invalid_side):
    """Nonfinite scores fail even when both engines return the same infinity."""
    finite = GenerationResult(
        token_counts=(1,), logprobs=(torch.tensor([[0.2, 0.5, 0.3]]).log(),)
    )
    invalid = GenerationResult(
        token_counts=(1,), logprobs=(torch.tensor([[-1.6, -0.7, nonfinite]]),)
    )
    actual = finite if invalid_side == "expected" else invalid
    expected = finite if invalid_side == "actual" else invalid

    with pytest.raises(AssertionError):
        assert_outputs_match(actual, expected)
