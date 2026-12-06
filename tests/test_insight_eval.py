"""Acceptance tests shared with the runnable synthetic evaluation."""

import pytest

from examples.evaluate_insights import CASES


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__.lstrip("_"))
def test_synthetic_insight_contract_in_both_modes(case):
    result = case()
    assert result.local, f"{result.case} (local): {result.check}"
    assert result.simulated_groq, f"{result.case} (simulated Groq): {result.check}"
