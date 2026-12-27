import pytest

from unittest.mock import patch

from agents.reviewer_agent import (
    verify_exact_grounding,
    review_report,
)


# ==================================================
# Sample Evidence
# ==================================================


SOURCE_TEXT = (
    "Local LLMs improve data privacy because "
    "sensitive information remains on local systems."
)


EVIDENCE = [
    {
        "source": "privacy.txt",
        "page": None,
        "content": SOURCE_TEXT,
    },
    {
        "source": "hardware.txt",
        "page": None,
        "content": "Local systems require hardware.",
    },
]


VALID_REPORT = (
    "Local LLMs improve data privacy because "
    "sensitive information remains on local systems [E1]."
)


# ==================================================
# Deterministic Verification Tests
# ==================================================


@pytest.mark.parametrize(
    "report, expected",
    [
        # 1. Exact match
        (
            VALID_REPORT,
            True,
        ),

        # 2. Citation after punctuation
        (
            SOURCE_TEXT + " [E1]",
            True,
        ),

        # 3. Extra whitespace
        (
            VALID_REPORT.replace(" ", "  "),
            True,
        ),

        # 4. Wrong citation
        (
            VALID_REPORT.replace("[E1]", "[E2]"),
            False,
        ),

        # 5. Invalid citation
        (
            VALID_REPORT.replace("[E1]", "[E9]"),
            False,
        ),

        # 6. Missing citation
        (
            SOURCE_TEXT,
            False,
        ),

        # 7. Unsupported additional claim
        (
            VALID_REPORT
            + " Electricity consumption falls by 90%.",
            False,
        ),

        # 8. Negated claim
        (
            VALID_REPORT.replace(
                "improve",
                "do not improve",
            ),
            False,
        ),

        # 9. Paraphrased claim
        (
            "Local LLMs enhance privacy by keeping "
            "sensitive data locally [E1].",
            False,
        ),

        # 10. Empty report
        (
            "",
            False,
        ),

        # 11. Multiple citations
        (
            SOURCE_TEXT + " [E1] [E2]",
            False,
        ),

        # 12. Citation without content
        (
            "[E1]",
            False,
        ),
    ],
)
def test_exact_grounding(report, expected):

    result = verify_exact_grounding(
        report,
        EVIDENCE,
    )

    assert result is expected


# ==================================================
# Hybrid Routing Tests
# ==================================================


def test_exact_match_skips_llm_claim_check():

    with (
        patch(
            "agents.reviewer_agent.check_evidence",
            return_value="YES",
        ) as evidence_check,

        patch(
            "agents.reviewer_agent.check_claims",
        ) as claim_check,

        patch(
            "agents.reviewer_agent.check_question",
            return_value="YES",
        ) as question_check,
    ):

        result = review_report(
            question="How do local LLMs improve privacy?",
            evidence=EVIDENCE,
            report=VALID_REPORT,
        )

        assert result.status == "approved"

        evidence_check.assert_called_once()

        claim_check.assert_not_called()

        question_check.assert_called_once()


def test_paraphrase_uses_semantic_verification():

    report = (
        "Local LLMs enhance privacy by keeping "
        "sensitive data locally [E1]."
    )

    with (
        patch(
            "agents.reviewer_agent.check_evidence",
            return_value="YES",
        ),

        patch(
            "agents.reviewer_agent.check_claims",
            return_value="YES",
        ) as claim_check,

        patch(
            "agents.reviewer_agent.check_question",
            return_value="YES",
        ),
    ):

        result = review_report(
            question="How do local LLMs improve privacy?",
            evidence=EVIDENCE,
            report=report,
        )

        claim_check.assert_called_once()

        assert result.status == "approved"


def test_unsupported_claim_is_rejected():

    report = (
        VALID_REPORT
        + " Electricity consumption falls by 90% [E1]."
    )

    with (
        patch(
            "agents.reviewer_agent.check_evidence",
            return_value="YES",
        ),

        patch(
            "agents.reviewer_agent.check_claims",
            return_value="NO",
        ) as claim_check,

        patch(
            "agents.reviewer_agent.check_question",
            return_value="YES",
        ),
    ):

        result = review_report(
            question="How do local LLMs improve privacy?",
            evidence=EVIDENCE,
            report=report,
        )

        claim_check.assert_called_once()

        assert result.status == "revision_required"


def test_exact_match_does_not_bypass_coverage():

    with (
        patch(
            "agents.reviewer_agent.check_evidence",
            return_value="YES",
        ),

        patch(
            "agents.reviewer_agent.check_claims",
        ) as claim_check,

        patch(
            "agents.reviewer_agent.check_question",
            return_value="NO",
        ),
    ):

        result = review_report(
            question="What is the price of a GPU?",
            evidence=EVIDENCE,
            report=VALID_REPORT,
        )

        claim_check.assert_not_called()

        assert result.status == "revision_required"