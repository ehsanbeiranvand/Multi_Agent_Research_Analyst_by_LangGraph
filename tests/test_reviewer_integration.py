import pytest

from core.state import create_initial_state
from tools.document_tools import load_documents
from agents.reviewer_agent import reviewer_agent


@pytest.fixture
def research_state(tmp_path, monkeypatch):

    data_path = tmp_path / "data"
    data_path.mkdir()

    (data_path / "privacy.txt").write_text(
        "Local LLMs improve data privacy because "
        "sensitive information remains on local systems.",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)

    state = create_initial_state(
        "How do local LLMs improve data privacy?"
    )

    state["evidence"] = load_documents("data")

    return state


def test_approved_report(research_state):

    research_state["draft_report"] = (
        "Local LLMs improve data privacy by keeping "
        "sensitive information on local systems [E1]."
    )

    result = reviewer_agent(research_state)

    print("\nApproved Report Test:")
    print("Status:", result.get("review_status"))
    print("Feedback:", result.get("review_feedback"))
    print("Error:", result.get("error"))

    assert result["error"] is None

    assert result["review_status"] == "approved"


def test_unsupported_claim(research_state):

    research_state["draft_report"] = (
        "Local LLMs improve data privacy [E1] "
        "and reduce electricity consumption "
        "by 90% [E1]."
    )

    result = reviewer_agent(research_state)

    print("\nUnsupported Claim Test:")
    print("Status:", result.get("review_status"))
    print("Feedback:", result.get("review_feedback"))
    print("Error:", result.get("error"))

    assert result["error"] is None

    assert result["review_status"] == (
        "revision_required"
    )

    assert result["review_feedback"].strip()