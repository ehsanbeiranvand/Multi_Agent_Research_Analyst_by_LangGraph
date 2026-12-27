from unittest.mock import patch

import pytest

from core.state import create_initial_state

from agents.analyst_agent import (
    format_evidence,
    analyst_agent,
)


@pytest.fixture
def sample_evidence():

    return [
        {
            "source": "privacy.pdf",
            "page": 1,
            "content": "Local LLMs improve privacy.",
        },
        {
            "source": "performance.txt",
            "page": None,
            "content": "Local LLMs require hardware.",
        },
    ]


def test_format_evidence(sample_evidence):

    result = format_evidence(sample_evidence)

    assert "[E1]" in result
    assert "[E2]" in result
    assert "Source: privacy.pdf" in result
    assert "Page: 1" in result
    assert "Page: N/A" in result
    assert "Local LLMs improve privacy." in result


def test_format_empty_evidence():

    assert format_evidence([]) == ""


def test_analyst_success(sample_evidence):

    state = create_initial_state(
        "Analyze local LLMs"
    )

    state["evidence"] = sample_evidence

    report = (
        "Local LLMs improve privacy [E1] "
        "but require hardware [E2]."
    )

    with patch(
        "agents.analyst_agent.generate_report",
        return_value=report,
    ):

        result = analyst_agent(state)

    assert result["draft_report"] == report
    assert result["review_status"] == "pending"
    assert result["error"] is None


def test_insufficient_evidence():

    state = create_initial_state(
        "Analyze local LLMs"
    )

    with patch(
        "agents.analyst_agent.generate_report"
    ) as mock_report:

        result = analyst_agent(state)

    assert result["draft_report"] == ""
    assert result["review_status"] == (
        "insufficient_evidence"
    )
    assert result["error"] is None

    mock_report.assert_not_called()


def test_review_feedback(sample_evidence):

    state = create_initial_state(
        "Analyze local LLMs"
    )

    state["evidence"] = sample_evidence

    state["review_feedback"] = (
        "Explain hardware limitations."
    )

    state["draft_report"] = "Previous report"

    with patch(
        "agents.analyst_agent.generate_report",
        return_value="Revised report [E2]",
    ) as mock_report:

        result = analyst_agent(state)

    mock_report.assert_called_once_with(
        question="Analyze local LLMs",
        evidence=sample_evidence,
        review_feedback="Explain hardware limitations.",
        previous_draft="Previous report",
    )

    assert result["draft_report"] == "Revised report [E2]"

    assert result["review_status"] == "pending"

    assert result["error"] is None


def test_empty_report(sample_evidence):

    state = create_initial_state(
        "Analyze local LLMs"
    )

    state["evidence"] = sample_evidence

    with patch(
        "agents.analyst_agent.generate_report",
        return_value="",
    ):

        result = analyst_agent(state)

    assert "Generated report is empty" in (
        result["error"]
    )


def test_error_handling(sample_evidence):

    state = create_initial_state(
        "Analyze local LLMs"
    )

    state["evidence"] = sample_evidence

    with patch(
        "agents.analyst_agent.generate_report",
        side_effect=RuntimeError("Model unavailable"),
    ):

        result = analyst_agent(state)

    assert "Model unavailable" in result["error"]