import pytest

from unittest.mock import patch

from core.state import create_initial_state

from agents.reviewer_agent import (
    review_report,
    reviewer_agent,
)


# ==================================================
# Test Data
# ==================================================

QUESTION = (
    "What are the benefits and limitations "
    "of local LLMs?"
)

BENEFIT = (
    "Local LLMs improve data privacy."
)

LIMITATION = (
    "Local LLMs require hardware resources such as RAM."
)

COMPLETE_REPORT = (
    "Local LLMs improve data privacy [E1].\n"
    "Local LLMs require hardware resources such as RAM [E2]."
)

INCOMPLETE_REPORT = (
    "Local LLMs improve data privacy [E1]."
)

COMPOUND_REPORT = (
    "Local LLMs improve data privacy [E1], "
    "and they require hardware resources "
    "such as RAM [E2]."
)


# ==================================================
# Evidence Fixture
# ==================================================

@pytest.fixture
def evidence():

    return [

        {
            "source": "research.pdf",
            "page": 1,
            "content": BENEFIT,
        },

        {
            "source": "research.pdf",
            "page": 2,
            "content": LIMITATION,
        },

    ]


# ==================================================
# Mock Atomic Evaluator
# ==================================================

def mock_atomic_answer(prompt):

    text = (
        prompt.split("Text:\n", 1)[1]
        .split("\n\nQuestion:", 1)[0]
        .strip()
    )

    question = (
        prompt.split("Question:\n", 1)[1]
        .split("\n\n", 1)[0]
        .strip()
    )

    if question == (
        "What is a benefit of local LLMs?"
    ):

        return (
            "YES"
            if text == BENEFIT
            else "NO"
        )

    if question == (
        "What is a limitation of local LLMs?"
    ):

        return (
            "YES"
            if text == LIMITATION
            else "NO"
        )

    return "NO"


# ==================================================
# Evaluation Helper
# ==================================================

def execute_review(
    evidence,
    report=COMPLETE_REPORT,
    question=QUESTION,
    evidence_answer="YES",
    claims_answer="YES",
    question_answer="YES",
):

    with patch(
        "agents.reviewer_agent.check_evidence",
        return_value=evidence_answer,
    ), patch(
        "agents.reviewer_agent.check_claims",
        return_value=claims_answer,
    ), patch(
        "agents.reviewer_agent.check_question",
        return_value=question_answer,
    ), patch(
        "agents.reviewer_agent.ask_binary",
        side_effect=mock_atomic_answer,
    ) as mock_binary:

        result = review_report(
            question=question,
            evidence=evidence,
            report=report,
        )

        call_count = mock_binary.call_count

    return result, call_count


# ==================================================
# Global Verification Success
# ==================================================

def test_global_success_skips_fallback(evidence):

    result, calls = execute_review(
        evidence=evidence,
    )

    assert result.status == "approved"

    assert calls == 0


# ==================================================
# Evidence Fallback
# ==================================================

def test_evidence_fallback_recovers(evidence):

    result, calls = execute_review(
        evidence=evidence,
        evidence_answer="NO",
    )

    assert result.status == "approved"

    assert calls == 3


# ==================================================
# Report Coverage Fallback
# ==================================================

def test_report_fallback_recovers(evidence):

    result, calls = execute_review(
        evidence=evidence,
        question_answer="NO",
    )

    assert result.status == "approved"

    assert calls == 3


# ==================================================
# Shared Cache Integration
# ==================================================

def test_both_fallbacks_share_cache(evidence):

    result, calls = execute_review(
        evidence=evidence,
        evidence_answer="NO",
        question_answer="NO",
    )

    assert result.status == "approved"

    # Evidence and report contain identical
    # normalized statements.
    # Three evaluations should be sufficient.

    assert calls == 3


# ==================================================
# Unsupported Claim Protection
# ==================================================

def test_unsupported_claim_blocks_fallback(evidence):

    result, calls = execute_review(
        evidence=evidence,
        report=(
            COMPLETE_REPORT
            + "\nLocal LLMs reduce costs by 90% [E1]."
        ),
        claims_answer="NO",
        question_answer="NO",
    )

    assert result.status == "revision_required"

    assert calls == 0


# ==================================================
# Ineligible Question Protection
# ==================================================

def test_ineligible_question_blocks_fallback(evidence):

    result, calls = execute_review(
        evidence=evidence,
        question=(
            "List three benefits of local LLMs."
        ),
        question_answer="NO",
    )

    assert result.status == "revision_required"

    assert calls == 0


# ==================================================
# Insufficient Evidence Protection
# ==================================================

def test_genuinely_insufficient_evidence(evidence):

    result, calls = execute_review(
        evidence=evidence[:1],
        report=INCOMPLETE_REPORT,
        evidence_answer="NO",
        question_answer="NO",
    )

    assert result.status == "insufficient_evidence"

    assert calls == 2


# ==================================================
# Incomplete Report Protection
# ==================================================

def test_genuinely_incomplete_report(evidence):

    result, calls = execute_review(
        evidence=evidence,
        report=INCOMPLETE_REPORT,
        question_answer="NO",
    )

    assert result.status == "revision_required"

    assert calls == 2


# ==================================================
# Invalid Report Structure Protection
# ==================================================

def test_compound_report_blocks_report_fallback(evidence):

    result, calls = execute_review(
        evidence=evidence,
        report=COMPOUND_REPORT,
        question_answer="NO",
    )

    assert result.status == "revision_required"

    assert calls == 0


# ==================================================
# Failed Evidence Fallback
# ==================================================

def test_failed_evidence_skips_report_fallback(evidence):

    with patch(
        "agents.reviewer_agent.check_evidence",
        return_value="NO",
    ), patch(
        "agents.reviewer_agent.check_claims",
        return_value="YES",
    ), patch(
        "agents.reviewer_agent.check_question",
        return_value="NO",
    ), patch(
        "agents.reviewer_agent.evaluate_atomic_coverage",
        return_value=False,
    ) as mock_atomic:

        result = review_report(
            question=QUESTION,
            evidence=evidence,
            report=COMPLETE_REPORT,
        )

    assert result.status == "insufficient_evidence"

    mock_atomic.assert_called_once()


# ==================================================
# Invalid Citation Protection
# ==================================================

def test_invalid_citation_blocks_semantic_review(evidence):

    state = create_initial_state(QUESTION)

    state["evidence"] = evidence

    state["draft_report"] = (
        "Local LLMs improve data privacy [E99]."
    )

    with patch(
        "agents.reviewer_agent.verify_sources",
        return_value={
            "is_valid": True,
            "verified_ids": ["E1", "E2"],
            "invalid_ids": [],
            "errors": [],
        },
    ), patch(
        "agents.reviewer_agent.review_report",
    ) as mock_review:

        result = reviewer_agent(state)

    assert result["review_status"] == (
        "revision_required"
    )

    assert result["error"] is None

    mock_review.assert_not_called()


# ==================================================
# Invalid Source Protection
# ==================================================

def test_invalid_source_blocks_semantic_review(evidence):

    state = create_initial_state(QUESTION)

    state["evidence"] = evidence

    state["draft_report"] = COMPLETE_REPORT

    with patch(
        "agents.reviewer_agent.verify_sources",
        return_value={
            "is_valid": False,
            "verified_ids": ["E1"],
            "invalid_ids": ["E2"],
            "errors": [
                "[E2] Evidence does not match original source."
            ],
        },
    ), patch(
        "agents.reviewer_agent.review_report",
    ) as mock_review:

        result = reviewer_agent(state)

    assert result["review_status"] == (
        "insufficient_evidence"
    )

    assert result["evidence"] == evidence[:1]

    assert result["draft_report"] == ""

    assert result["error"] is None

    mock_review.assert_not_called()