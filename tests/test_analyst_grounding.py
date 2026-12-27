import pytest

from core.state import create_initial_state

from tools.document_tools import load_documents

from agents.analyst_agent import analyst_agent

from agents.reviewer_agent import reviewer_agent


# ==================================================
# Test Configuration
# ==================================================


QUESTION = (
    "How do local LLMs improve data privacy?"
)


SOURCE_CONTENT = (
    "Local LLMs improve data privacy because "
    "sensitive information remains on local systems."
)


REJECTED_REPORT = (
    "Local LLMs improve data privacy by keeping "
    "sensitive information on local systems [E1]. "
    "They also reduce electricity consumption "
    "by 90% [E1]. "
    "They eliminate all security risks [E1]."
)


REVIEW_FEEDBACK = (
    "Review all factual claims and remove or "
    "correct claims not supported by the "
    "available evidence."
)


# ==================================================
# Research State Fixture
# ==================================================


@pytest.fixture
def research_state(tmp_path, monkeypatch):

    data_path = tmp_path / "data"

    data_path.mkdir()

    document = data_path / "privacy.txt"

    document.write_text(
        SOURCE_CONTENT,
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)

    state = create_initial_state(QUESTION)

    state["evidence"] = load_documents("data")

    return state


# ==================================================
# Analyst and Reviewer Execution
# ==================================================


def generate_and_review(state):

    analyst_result = analyst_agent(state)

    print("\nAnalyst Error:")

    print(analyst_result.get("error"))

    assert analyst_result["error"] is None

    state.update(analyst_result)

    report = state["draft_report"]

    print("\nGenerated Report:")

    print(report)

    assert report.strip()

    assert "[E1]" in report

    reviewer_result = reviewer_agent(state)

    print("\nReviewer Status:")

    print(reviewer_result["review_status"])

    print("\nReviewer Feedback:")

    print(reviewer_result["review_feedback"])

    print("\nReviewer Error:")

    print(reviewer_result["error"])

    assert reviewer_result["error"] is None

    assert reviewer_result["review_status"] == (
        "approved"
    )

    return report


# ==================================================
# Test 1: Initial Grounded Report
# ==================================================


def test_initial_grounded_report(research_state):

    print("\n" + "=" * 60)

    print("INITIAL GROUNDED REPORT TEST")

    print("=" * 60)

    report = generate_and_review(
        research_state
    )

    assert "90%" not in report


# ==================================================
# Test 2: Grounded Report Regeneration
# ==================================================


def test_grounded_report_regeneration(
    research_state,
):

    print("\n" + "=" * 60)

    print("GROUNDED REPORT REGENERATION TEST")

    print("=" * 60)

    research_state["draft_report"] = (
        REJECTED_REPORT
    )

    research_state["review_feedback"] = (
        REVIEW_FEEDBACK
    )

    research_state["review_status"] = (
        "revision_required"
    )

    print("\nPrevious Rejected Report:")

    print(REJECTED_REPORT)

    report = generate_and_review(
        research_state
    )

    normalized_report = report.casefold()

    assert report != REJECTED_REPORT

    assert "90%" not in normalized_report

    assert "electricity" not in normalized_report

    assert "eliminate all security risks" not in (
        normalized_report
    )

    assert "review feedback:" not in (
        normalized_report
    )

    assert "revised analysis:" not in (
        normalized_report
    )