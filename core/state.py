from typing import TypedDict, Literal, Optional


# ==================================================
# Evidence Schema
# ==================================================


class Evidence(TypedDict):

    source: str

    page: Optional[int]

    content: str


# ==================================================
# Shared Research State
# ==================================================


class ResearchState(TypedDict):

    question: str

    research_task: str

    evidence: list[Evidence]

    draft_report: str

    review_feedback: str

    review_status: Literal[
        "pending",
        "approved",
        "insufficient_evidence",
        "revision_required",
    ]

    next_agent: Literal[
        "research",
        "analyst",
        "reviewer",
        "finish",
    ]

    iteration: int

    research_attempts: int

    final_report: str

    error: Optional[str]


# ==================================================
# Initial State Factory
# ==================================================


def create_initial_state(
    question: str,
) -> ResearchState:

    question = question.strip()

    if not question:

        raise ValueError(
            "Research question cannot be empty."
        )

    return {
        "question": question,

        "research_task": "",

        "evidence": [],

        "draft_report": "",

        "review_feedback": "",

        "review_status": "pending",

        "next_agent": "research",

        "iteration": 0,

        "research_attempts": 0,

        "final_report": "",

        "error": None,
    }