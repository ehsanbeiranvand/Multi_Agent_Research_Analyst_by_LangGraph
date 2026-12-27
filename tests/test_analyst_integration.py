import re

from core.state import create_initial_state
from agents.analyst_agent import analyst_agent


def test_analyst_integration():

    state = create_initial_state(
        "Analyze the advantages and limitations "
        "of local LLMs."
    )

    state["evidence"] = [
        {
            "source": "privacy.txt",
            "page": None,
            "content": (
                "Local LLMs improve data privacy "
                "because sensitive information "
                "remains on local systems."
            ),
        },
        {
            "source": "hardware.txt",
            "page": None,
            "content": (
                "Local LLMs require sufficient "
                "RAM and processing power."
            ),
        },
        {
            "source": "cost.txt",
            "page": None,
            "content": (
                "Local LLMs can reduce recurring "
                "API subscription costs."
            ),
        },
    ]

    result = analyst_agent(state)

    print("\nAnalyst Agent Report:\n")
    print(result.get("draft_report", ""))

    print("\nReview Status:")
    print(result.get("review_status"))

    print("\nError:")
    print(result.get("error"))

    assert result["error"] is None

    report = result["draft_report"]

    assert isinstance(report, str)
    assert report.strip()

    assert result["review_status"] == "pending"

    citations = set(
        re.findall(r"\[E(\d+)\]", report)
    )

    assert citations

    valid_citations = {
        str(index)
        for index in range(
            1, len(state["evidence"]) + 1
        )
    }

    assert citations.issubset(valid_citations)