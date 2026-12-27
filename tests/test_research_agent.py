from unittest.mock import patch

import pytest

from core.state import create_initial_state
from agents.research_agent import research_agent


@pytest.fixture
def sample_documents():

    return [
        {
            "source": "privacy.pdf",
            "page": 1,
            "content": "Local LLM improves privacy.",
        },
        {
            "source": "robotics.pdf",
            "page": 2,
            "content": "Robotics and electronics.",
        },
    ]


def test_research_success(sample_documents):

    state = create_initial_state("Local LLM privacy")

    with patch(
        "agents.research_agent.generate_search_query",
        return_value="LLM privacy",
    ), patch(
        "agents.research_agent.load_documents",
        return_value=sample_documents,
    ):

        result = research_agent(state)

    assert result["error"] is None
    assert len(result["evidence"]) == 1
    assert result["evidence"][0]["source"] == "privacy.pdf"


def test_empty_query_fallback(sample_documents):

    state = create_initial_state("LLM privacy")

    with patch(
        "agents.research_agent.generate_search_query",
        return_value="",
    ), patch(
        "agents.research_agent.load_documents",
        return_value=sample_documents,
    ):

        result = research_agent(state)

    assert len(result["evidence"]) == 1


def test_no_match_fallback(sample_documents):

    state = create_initial_state("LLM privacy")

    with patch(
        "agents.research_agent.generate_search_query",
        return_value="Agriculture",
    ), patch(
        "agents.research_agent.load_documents",
        return_value=sample_documents,
    ):

        result = research_agent(state)

    assert len(result["evidence"]) == 1


def test_no_evidence():

    state = create_initial_state("LLM privacy")

    with patch(
        "agents.research_agent.generate_search_query",
        return_value="LLM privacy",
    ), patch(
        "agents.research_agent.load_documents",
        return_value=[],
    ):

        result = research_agent(state)

    assert result["evidence"] == []
    assert result["error"] is None


def test_duplicate_evidence(sample_documents):

    state = create_initial_state("LLM privacy")

    state["evidence"] = [sample_documents[0]]

    with patch(
        "agents.research_agent.generate_search_query",
        return_value="LLM privacy",
    ), patch(
        "agents.research_agent.load_documents",
        return_value=sample_documents,
    ):

        result = research_agent(state)

    assert len(result["evidence"]) == 1


def test_review_feedback():

    state = create_initial_state("LLM privacy")

    state["research_task"] = "Find privacy evidence"
    state["review_feedback"] = "Find stronger evidence"

    with patch(
        "agents.research_agent.generate_search_query",
        return_value="privacy",
    ) as mock_query, patch(
        "agents.research_agent.load_documents",
        return_value=[],
    ):

        research_agent(state)

    mock_query.assert_called_once_with(
        question="LLM privacy",
        research_task="Find privacy evidence",
        review_feedback="Find stronger evidence",
    )


def test_error_handling():

    state = create_initial_state("LLM privacy")

    with patch(
        "agents.research_agent.generate_search_query",
        side_effect=RuntimeError("Model unavailable"),
    ):

        result = research_agent(state)

    assert "Model unavailable" in result["error"]