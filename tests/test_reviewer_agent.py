from unittest.mock import patch

import pytest

from core.state import create_initial_state

from agents.reviewer_agent import (
    validate_citations,
    verify_sources,
    ReviewResult,
    reviewer_agent,
)


@pytest.fixture
def sample_evidence():

    return [
        {
            "source": "privacy.txt",
            "page": None,
            "content": "Local LLMs improve privacy.",
        }
    ]


@pytest.fixture
def sample_state(sample_evidence):

    state = create_initial_state(
        "Analyze local LLM privacy."
    )

    state["evidence"] = sample_evidence

    state["draft_report"] = (
        "Local LLMs improve privacy [E1]."
    )

    return state


# Layer 1: Citation Validation


def test_valid_citation(sample_evidence):

    result = validate_citations(
        "Local LLMs improve privacy [E1].",
        sample_evidence,
    )

    assert result["is_valid"] is True


def test_invalid_citation(sample_evidence):

    result = validate_citations(
        "Local LLMs improve privacy [E9].",
        sample_evidence,
    )

    assert result["is_valid"] is False
    assert result["invalid_citations"] == ["9"]


def test_missing_citation(sample_evidence):

    result = validate_citations(
        "Local LLMs improve privacy.",
        sample_evidence,
    )

    assert result["is_valid"] is False


# Layer 2: Source Verification


def test_valid_source(tmp_path, sample_evidence):

    (tmp_path / "privacy.txt").write_text(
        "Local LLMs improve privacy.",
        encoding="utf-8",
    )

    result = verify_sources(
        sample_evidence,
        str(tmp_path),
    )

    assert result["is_valid"] is True
    assert result["verified_ids"] == ["E1"]


def test_modified_source(tmp_path, sample_evidence):

    (tmp_path / "privacy.txt").write_text(
        "Modified document content.",
        encoding="utf-8",
    )

    result = verify_sources(
        sample_evidence,
        str(tmp_path),
    )

    assert result["is_valid"] is False
    assert result["invalid_ids"] == ["E1"]


def test_missing_source(tmp_path, sample_evidence):

    result = verify_sources(
        sample_evidence,
        str(tmp_path),
    )

    assert result["is_valid"] is False
    assert result["invalid_ids"] == ["E1"]


# Layer 3: Structured Output


def test_invalid_review_status():

    with pytest.raises(ValueError):

        ReviewResult(
            status="unknown",
            unsupported_claims=[],
            missing_information=[],
            feedback="Invalid status",
        )


# Main Reviewer Agent


@pytest.mark.parametrize(
    "status, unsupported, missing",
    [
        ("approved", [], []),
        (
            "revision_required",
            ["Unsupported claim"],
            [],
        ),
        (
            "insufficient_evidence",
            [],
            ["Missing information"],
        ),
    ],
)
def test_review_decisions(
    sample_state,
    status,
    unsupported,
    missing,
):

    review = ReviewResult(
        status=status,
        unsupported_claims=unsupported,
        missing_information=missing,
        feedback="Review completed.",
    )

    with patch(
        "agents.reviewer_agent.verify_sources",
        return_value={"is_valid": True},
    ), patch(
        "agents.reviewer_agent.review_report",
        return_value=review,
    ):

        result = reviewer_agent(sample_state)

    assert result["review_status"] == status
    assert result["error"] is None

    assert "Review completed." in (
        result["review_feedback"]
    )

    for item in unsupported + missing:

        assert item in result["review_feedback"]


def test_no_evidence():

    state = create_initial_state("Analyze LLMs")

    with patch(
        "agents.reviewer_agent.review_report"
    ) as mock_review:

        result = reviewer_agent(state)

    assert result["review_status"] == (
        "insufficient_evidence"
    )

    mock_review.assert_not_called()


def test_empty_report(sample_state):

    sample_state["draft_report"] = ""

    with patch(
        "agents.reviewer_agent.review_report"
    ) as mock_review:

        result = reviewer_agent(sample_state)

    assert result["review_status"] == (
        "revision_required"
    )

    mock_review.assert_not_called()


def test_invalid_source_cleanup(sample_state):

    with patch(
        "agents.reviewer_agent.verify_sources",
        return_value={
            "is_valid": False,
            "invalid_ids": ["E1"],
            "errors": ["Source mismatch"],
        },
    ), patch(
        "agents.reviewer_agent.review_report"
    ) as mock_review:

        result = reviewer_agent(sample_state)

    assert result["review_status"] == (
        "insufficient_evidence"
    )

    assert result["evidence"] == []
    assert result["draft_report"] == ""
    assert "Source mismatch" in result["review_feedback"]

    mock_review.assert_not_called()


def test_invalid_citation_routing(sample_state):

    sample_state["draft_report"] = (
        "Unsupported citation [E9]."
    )

    with patch(
        "agents.reviewer_agent.verify_sources",
        return_value={"is_valid": True},
    ), patch(
        "agents.reviewer_agent.review_report"
    ) as mock_review:

        result = reviewer_agent(sample_state)

    assert result["review_status"] == (
        "revision_required"
    )

    assert "Invalid citation" in (
        result["review_feedback"]
    )

    mock_review.assert_not_called()


def test_error_handling(sample_state):

    with patch(
        "agents.reviewer_agent.verify_sources",
        return_value={"is_valid": True},
    ), patch(
        "agents.reviewer_agent.review_report",
        side_effect=RuntimeError("Model unavailable"),
    ):

        result = reviewer_agent(sample_state)

    assert result["review_status"] == "pending"
    assert "Model unavailable" in result["error"]