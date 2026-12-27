import pytest

from agents.reviewer_agent import (
    determine_review_status,
    ReviewResult,
)


@pytest.mark.parametrize(
    "evidence, claims, coverage, expected",
    [
        (True, True, True, "approved"),

        (True, True, False, "revision_required"),

        (True, False, True, "revision_required"),

        (True, False, False, "revision_required"),

        (False, True, True, "insufficient_evidence"),

        (False, True, False, "insufficient_evidence"),

        (False, False, True, "insufficient_evidence"),

        (False, False, False, "insufficient_evidence"),
    ],
)
def test_all_decision_combinations(
    evidence,
    claims,
    coverage,
    expected,
):

    result = determine_review_status(
        evidence_sufficient=evidence,
        claims_supported=claims,
        question_answered=coverage,
    )

    assert isinstance(result, ReviewResult)

    assert result.status == expected

    assert result.feedback.strip()