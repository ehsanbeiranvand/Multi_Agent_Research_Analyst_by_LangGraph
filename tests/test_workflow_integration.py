from unittest.mock import Mock

import pytest

from core.state import create_initial_state

from config.settings import (
    MAX_ITERATIONS,
    MAX_RESEARCH_ATTEMPTS,
)

import workflows.research_graph as graph_module


# ==================================================
# Sample Evidence
# ==================================================


SAMPLE_EVIDENCE = [
    {
        "source": "privacy.txt",
        "page": None,
        "content": (
            "Local LLMs improve data privacy "
            "because sensitive information "
            "remains on local systems."
        ),
    }
]


SAMPLE_REPORT = (
    "Local LLMs improve data privacy by keeping "
    "sensitive information on local systems [E1]."
)


# ==================================================
# Mock Agent Fixtures
# ==================================================


@pytest.fixture
def mock_agents(monkeypatch):

    research = Mock(
        return_value={
            "evidence": SAMPLE_EVIDENCE,
            "error": None,
        }
    )

    analyst = Mock(
        return_value={
            "draft_report": SAMPLE_REPORT,
            "review_status": "pending",
            "error": None,
        }
    )

    reviewer = Mock(
        return_value={
            "review_status": "approved",
            "review_feedback": "Report approved.",
            "error": None,
        }
    )

    monkeypatch.setattr(
        graph_module,
        "research_agent",
        research,
    )

    monkeypatch.setattr(
        graph_module,
        "analyst_agent",
        analyst,
    )

    monkeypatch.setattr(
        graph_module,
        "reviewer_agent",
        reviewer,
    )

    return research, analyst, reviewer


# ==================================================
# Workflow Execution Helper
# ==================================================


def execute_workflow():

    graph = graph_module.build_research_graph()

    state = create_initial_state(
        "How do local LLMs improve data privacy?"
    )

    return graph.invoke(
        state,
        config={
            "recursion_limit": 50,
        },
    )


# ==================================================
# Test 1: Successful Workflow
# ==================================================


def test_successful_workflow(mock_agents):

    research, analyst, reviewer = mock_agents

    result = execute_workflow()

    assert result["next_agent"] == "finish"

    assert result["review_status"] == "approved"

    assert result["final_report"] == SAMPLE_REPORT

    assert result["error"] is None

    assert result["iteration"] == 1

    assert result["research_attempts"] == 1

    assert research.call_count == 1

    assert analyst.call_count == 1

    assert reviewer.call_count == 1


# ==================================================
# Test 2: Selective Analyst Retry
# ==================================================


def test_analyst_retry(mock_agents):

    research, analyst, reviewer = mock_agents

    reviewer.side_effect = [
        {
            "review_status": "revision_required",
            "review_feedback": "Improve factual accuracy.",
            "error": None,
        },
        {
            "review_status": "approved",
            "review_feedback": "Report approved.",
            "error": None,
        },
    ]

    result = execute_workflow()

    assert result["review_status"] == "approved"

    assert result["final_report"] == SAMPLE_REPORT

    assert result["error"] is None

    assert result["iteration"] == 2

    assert result["research_attempts"] == 1

    assert research.call_count == 1

    assert analyst.call_count == 2

    assert reviewer.call_count == 2

    second_analyst_state = (
        analyst.call_args_list[1].args[0]
    )

    assert second_analyst_state["review_feedback"] == (
        "Improve factual accuracy."
    )


# ==================================================
# Test 3: Selective Research Retry
# ==================================================


def test_research_retry(mock_agents):

    research, analyst, reviewer = mock_agents

    reviewer.side_effect = [
        {
            "review_status": "insufficient_evidence",
            "review_feedback": "Find additional evidence.",
            "error": None,
        },
        {
            "review_status": "approved",
            "review_feedback": "Report approved.",
            "error": None,
        },
    ]

    result = execute_workflow()

    assert result["review_status"] == "approved"

    assert result["final_report"] == SAMPLE_REPORT

    assert result["error"] is None

    assert result["iteration"] == 2

    assert result["research_attempts"] == 2

    assert research.call_count == 2

    assert analyst.call_count == 2

    assert reviewer.call_count == 2

    second_research_state = (
        research.call_args_list[1].args[0]
    )

    assert "Find additional evidence." in (
        second_research_state["research_task"]
    )


# ==================================================
# Test 4: Research Limit
# ==================================================


def test_research_limit(mock_agents):

    research, analyst, reviewer = mock_agents

    research.return_value = {
        "evidence": [],
        "error": None,
    }

    result = execute_workflow()

    assert result["next_agent"] == "finish"

    assert result["final_report"] == ""

    assert result["research_attempts"] == (
        MAX_RESEARCH_ATTEMPTS
    )

    assert result["iteration"] == 0

    assert "Maximum research attempts" in (
        result["error"]
    )

    assert research.call_count == (
        MAX_RESEARCH_ATTEMPTS
    )

    analyst.assert_not_called()

    reviewer.assert_not_called()


# ==================================================
# Test 5: Review Limit
# ==================================================


def test_review_limit(mock_agents):

    research, analyst, reviewer = mock_agents

    reviewer.return_value = {
        "review_status": "revision_required",
        "review_feedback": "Report needs correction.",
        "error": None,
    }

    result = execute_workflow()

    assert result["next_agent"] == "finish"

    assert result["final_report"] == ""

    assert result["iteration"] == MAX_ITERATIONS

    assert "Maximum review iterations" in (
        result["error"]
    )

    assert research.call_count == 1

    assert analyst.call_count == MAX_ITERATIONS

    assert reviewer.call_count == MAX_ITERATIONS


# ==================================================
# Test 6: Agent Error Handling
# ==================================================


def test_agent_error(mock_agents):

    research, analyst, reviewer = mock_agents

    research.return_value = {
        "error": "Research Agent: Simulated failure.",
    }

    result = execute_workflow()

    assert result["next_agent"] == "finish"

    assert result["final_report"] == ""

    assert result["error"] == (
        "Research Agent: Simulated failure."
    )

    assert research.call_count == 1

    analyst.assert_not_called()

    reviewer.assert_not_called()