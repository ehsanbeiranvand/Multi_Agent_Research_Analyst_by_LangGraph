from core.state import ResearchState

from config.settings import (
    MAX_ITERATIONS,
    MAX_RESEARCH_ATTEMPTS,
)


# ==================================================
# Research Task Assignment
# ==================================================


def create_research_task(
    question: str,
    feedback: str = "",
) -> str:

    task = (
        "Collect reliable evidence from local documents "
        "to answer the following research question:\n"
        f"{question}"
    )

    if feedback.strip():

        task += (
            "\n\nAddress the following review feedback:\n"
            f"{feedback}"
        )

    return task


# ==================================================
# Research Routing and Retry Control
# ==================================================


def route_to_research(
    state: ResearchState,
) -> dict:

    if state["research_attempts"] >= MAX_RESEARCH_ATTEMPTS:

        return {
            "next_agent": "finish",
            "final_report": "",
            "error": (
                "Supervisor Agent: "
                "Maximum research attempts reached "
                "without sufficient evidence."
            ),
        }

    research_task = create_research_task(
        question=state["question"],
        feedback=state["review_feedback"],
    )

    return {
        "next_agent": "research",

        "research_task": research_task,

        "research_attempts": (
            state["research_attempts"] + 1
        ),

        "draft_report": "",

        "review_status": "pending",

        "final_report": "",
    }


# ==================================================
# Supervisor Agent
# ==================================================


def supervisor_agent(
    state: ResearchState,
) -> dict:

    # ----------------------------------------------
    # Step 1: System Error Handling
    # ----------------------------------------------

    if state["error"]:

        return {
            "next_agent": "finish",
            "final_report": "",
        }

    # ----------------------------------------------
    # Step 2: Approved Report
    # ----------------------------------------------

    if state["review_status"] == "approved":

        if not state["draft_report"].strip():

            return {
                "next_agent": "finish",
                "final_report": "",
                "error": (
                    "Supervisor Agent: "
                    "Approved report is empty."
                ),
            }

        return {
            "next_agent": "finish",
            "final_report": state["draft_report"],
            "error": None,
        }

    # ----------------------------------------------
    # Step 3: Review Iteration Limit
    # ----------------------------------------------

    if state["iteration"] >= MAX_ITERATIONS:

        return {
            "next_agent": "finish",
            "final_report": "",
            "error": (
                "Supervisor Agent: "
                "Maximum review iterations reached "
                "without approval."
            ),
        }

    # ----------------------------------------------
    # Step 4: Insufficient Evidence
    # ----------------------------------------------

    if state["review_status"] == "insufficient_evidence":

        return route_to_research(state)

    # ----------------------------------------------
    # Step 5: Initial Research
    # ----------------------------------------------

    if not state["research_task"].strip():

        return route_to_research(state)

    # ----------------------------------------------
    # Step 6: No Evidence Available
    # ----------------------------------------------

    if not state["evidence"]:

        return route_to_research(state)

    # ----------------------------------------------
    # Step 7: Report Revision
    # ----------------------------------------------

    if state["review_status"] == "revision_required":

        return {
            "next_agent": "analyst",
            "review_status": "pending",
            "final_report": "",
        }

    # ----------------------------------------------
    # Step 8: Report Generation
    # ----------------------------------------------

    if not state["draft_report"].strip():

        return {
            "next_agent": "analyst",
        }

    # ----------------------------------------------
    # Step 9: Report Review
    # ----------------------------------------------

    return {
        "next_agent": "reviewer",
        "iteration": state["iteration"] + 1,
    }