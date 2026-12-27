import pytest

from core.state import create_initial_state

from config.settings import (
    MAX_ITERATIONS,
    MAX_RESEARCH_ATTEMPTS,
)

from agents.supervisor_agent import (
    supervisor_agent,
)


# ==================================================
# Test Fixtures
# ==================================================


@pytest.fixture
def initial_state():

    return create_initial_state(
        "How do local LLMs improve data privacy?"
    )


@pytest.fixture
def researched_state(initial_state):

    initial_state.update({
        "research_task": "Collect evidence",

        "research_attempts": 1,

        "evidence": [
            {
                "source": "privacy.txt",

                "page": None,

                "content": (
                    "Local LLMs keep sensitive "
                    "information on local systems."
                ),
            }
        ],
    })

    return initial_state


@pytest.fixture
def drafted_state(researched_state):

    researched_state["draft_report"] = (
        "Local LLMs improve data privacy [E1]."
    )

    return researched_state


# ==================================================
# Test 1: Initial Research
# ==================================================


def test_initial_research(initial_state):

    result = supervisor_agent(initial_state)

    assert result["next_agent"] == "research"

    assert result["research_attempts"] == 1

    assert result["research_task"]


# ==================================================
# Test 2: Successful Research
# ==================================================


def test_successful_research(researched_state):

    result = supervisor_agent(researched_state)

    assert result["next_agent"] == "analyst"


# ==================================================
# Test 3: Report Generation
# ==================================================


def test_report_generation(drafted_state):

    result = supervisor_agent(drafted_state)

    assert result["next_agent"] == "reviewer"

    assert result["iteration"] == 1


# ==================================================
# Test 4: Approved Report
# ==================================================


def test_approved_report(drafted_state):

    drafted_state["review_status"] = "approved"

    result = supervisor_agent(drafted_state)

    assert result["next_agent"] == "finish"

    assert result["final_report"] == (
        drafted_state["draft_report"]
    )

    assert result["error"] is None


# ==================================================
# Test 5: Revision Required
# ==================================================


def test_revision_required(drafted_state):

    drafted_state["review_status"] = (
        "revision_required"
    )

    result = supervisor_agent(drafted_state)

    assert result["next_agent"] == "analyst"

    assert result["review_status"] == "pending"


# ==================================================
# Test 6: Insufficient Evidence
# ==================================================


def test_insufficient_evidence(drafted_state):

    drafted_state["review_status"] = (
        "insufficient_evidence"
    )

    result = supervisor_agent(drafted_state)

    assert result["next_agent"] == "research"

    assert result["research_attempts"] == 2

    assert result["draft_report"] == ""


# ==================================================
# Test 7: System Error
# ==================================================


def test_system_error(initial_state):

    initial_state["error"] = "Research Agent failed."

    result = supervisor_agent(initial_state)

    initial_state.update(result)

    assert initial_state["next_agent"] == "finish"

    assert initial_state["final_report"] == ""

    assert initial_state["error"] == (
        "Research Agent failed."
    )


# ==================================================
# Test 8: Maximum Review Iterations
# ==================================================


def test_maximum_review_iterations(drafted_state):

    drafted_state["iteration"] = MAX_ITERATIONS

    drafted_state["review_status"] = (
        "revision_required"
    )

    result = supervisor_agent(drafted_state)

    assert result["next_agent"] == "finish"

    assert result["final_report"] == ""

    assert "Maximum review iterations" in (
        result["error"]
    )


# ==================================================
# Test 9: Maximum Research Attempts
# ==================================================


def test_maximum_research_attempts(initial_state):

    initial_state["research_attempts"] = (
        MAX_RESEARCH_ATTEMPTS
    )

    result = supervisor_agent(initial_state)

    assert result["next_agent"] == "finish"

    assert result["final_report"] == ""

    assert "Maximum research attempts" in (
        result["error"]
    )


# ==================================================
# Test 10: No Evidence
# ==================================================


def test_no_evidence(initial_state):

    initial_state["research_task"] = (
        "Collect evidence"
    )

    initial_state["research_attempts"] = 1

    result = supervisor_agent(initial_state)

    assert result["next_agent"] == "research"

    assert result["research_attempts"] == 2


# ==================================================
# Test 11: Approval at Iteration Limit
# ==================================================


def test_approval_at_iteration_limit(drafted_state):

    drafted_state["iteration"] = MAX_ITERATIONS

    drafted_state["review_status"] = "approved"

    result = supervisor_agent(drafted_state)

    assert result["next_agent"] == "finish"

    assert result["final_report"]

    assert result["error"] is None


# ==================================================
# Test 12: Success at Research Limit
# ==================================================


def test_success_at_research_limit(researched_state):

    researched_state["research_attempts"] = (
        MAX_RESEARCH_ATTEMPTS
    )

    result = supervisor_agent(researched_state)

    assert result["next_agent"] == "analyst"


# ==================================================
# Test 13: Empty Approved Report
# ==================================================


def test_empty_approved_report(initial_state):

    initial_state["review_status"] = "approved"

    result = supervisor_agent(initial_state)

    assert result["next_agent"] == "finish"

    assert result["final_report"] == ""

    assert "Approved report is empty" in (
        result["error"]
    )


# ==================================================
# Test 14: Research Feedback Transfer
# ==================================================


def test_research_feedback_transfer(drafted_state):

    drafted_state["review_status"] = (
        "insufficient_evidence"
    )

    drafted_state["review_feedback"] = (
        "Find more evidence about data privacy."
    )

    result = supervisor_agent(drafted_state)

    assert drafted_state["review_feedback"] in (
        result["research_task"]
    )


# ==================================================
# Test 15: Draft and Feedback Preservation
# ==================================================


def test_draft_preservation(drafted_state):

    previous_draft = drafted_state["draft_report"]

    drafted_state["review_status"] = (
        "revision_required"
    )

    drafted_state["review_feedback"] = (
        "Remove unsupported claims."
    )

    result = supervisor_agent(drafted_state)

    drafted_state.update(result)

    assert drafted_state["draft_report"] == (
        previous_draft
    )

    assert drafted_state["review_feedback"] == (
        "Remove unsupported claims."
    )

    assert drafted_state["next_agent"] == "analyst"


# ==================================================
# Test 16: Consecutive Research Failures
# ==================================================


def test_consecutive_research_failures(initial_state):

    for attempt in range(MAX_RESEARCH_ATTEMPTS):

        result = supervisor_agent(initial_state)

        initial_state.update(result)

        assert initial_state["next_agent"] == (
            "research"
        )

        assert initial_state["research_attempts"] == (
            attempt + 1
        )

        # Simulate unsuccessful Research Agent
        initial_state["evidence"] = []

    result = supervisor_agent(initial_state)

    initial_state.update(result)

    assert initial_state["next_agent"] == "finish"

    assert initial_state["research_attempts"] == (
        MAX_RESEARCH_ATTEMPTS
    )

    assert initial_state["final_report"] == ""

    assert initial_state["error"]


# ==================================================
# Test 17: Consecutive Review Failures
# ==================================================


def test_consecutive_review_failures(drafted_state):

    for iteration in range(MAX_ITERATIONS):

        result = supervisor_agent(drafted_state)

        drafted_state.update(result)

        assert drafted_state["next_agent"] == (
            "reviewer"
        )

        assert drafted_state["iteration"] == (
            iteration + 1
        )

        # Simulate Reviewer rejection
        drafted_state["review_status"] = (
            "revision_required"
        )

        if iteration + 1 < MAX_ITERATIONS:

            result = supervisor_agent(drafted_state)

            drafted_state.update(result)

            assert drafted_state["next_agent"] == (
                "analyst"
            )

            # Simulate Analyst revision
            drafted_state["draft_report"] = (
                "Revised privacy report [E1]."
            )

            drafted_state["review_status"] = (
                "pending"
            )

    result = supervisor_agent(drafted_state)

    drafted_state.update(result)

    assert drafted_state["next_agent"] == "finish"

    assert drafted_state["iteration"] == (
        MAX_ITERATIONS
    )

    assert drafted_state["final_report"] == ""

    assert drafted_state["error"]