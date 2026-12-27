import pytest

from core.state import create_initial_state


def test_initial_state():
    state = create_initial_state("Compare local and cloud LLMs")

    assert state["question"] == "Compare local and cloud LLMs"
    assert state["research_task"] == ""
    assert state["evidence"] == []
    assert state["draft_report"] == ""
    assert state["review_feedback"] == ""
    assert state["review_status"] == "pending"
    assert state["next_agent"] == "research"
    assert state["iteration"] == 0
    assert state["final_report"] == ""
    assert state["error"] is None


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question(question):
    with pytest.raises(ValueError):
        create_initial_state(question)


def test_question_normalization():
    state = create_initial_state("  AI Research  ")

    assert state["question"] == "AI Research"


def test_state_isolation():
    state1 = create_initial_state("Question 1")
    state2 = create_initial_state("Question 2")

    assert state1["evidence"] is not state2["evidence"]