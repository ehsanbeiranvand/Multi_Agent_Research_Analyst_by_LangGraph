from typing import Literal

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from core.state import ResearchState

from agents.supervisor_agent import supervisor_agent
from agents.research_agent import research_agent
from agents.analyst_agent import analyst_agent
from agents.reviewer_agent import reviewer_agent


# ==================================================
# Conditional Routing
# ==================================================


def route_next_agent(
    state: ResearchState,
) -> Literal[
    "research",
    "analyst",
    "reviewer",
    "finish",
]:

    return state["next_agent"]


# ==================================================
# Build Multi-Agent Graph
# ==================================================


def build_research_graph():

    workflow = StateGraph(ResearchState)

    # ----------------------------------------------
    # Register Agent Nodes
    # ----------------------------------------------

    workflow.add_node(
        "supervisor",
        supervisor_agent,
    )

    workflow.add_node(
        "research",
        research_agent,
    )

    workflow.add_node(
        "analyst",
        analyst_agent,
    )

    workflow.add_node(
        "reviewer",
        reviewer_agent,
    )

    # ----------------------------------------------
    # Entry Point
    # ----------------------------------------------

    workflow.add_edge(
        START,
        "supervisor",
    )

    # ----------------------------------------------
    # Supervisor Conditional Routing
    # ----------------------------------------------

    workflow.add_conditional_edges(
        "supervisor",
        route_next_agent,
        {
            "research": "research",

            "analyst": "analyst",

            "reviewer": "reviewer",

            "finish": END,
        },
    )

    # ----------------------------------------------
    # Return Control to Supervisor
    # ----------------------------------------------

    workflow.add_edge(
        "research",
        "supervisor",
    )

    workflow.add_edge(
        "analyst",
        "supervisor",
    )

    workflow.add_edge(
        "reviewer",
        "supervisor",
    )

    # ----------------------------------------------
    # Compile Graph
    # ----------------------------------------------

    return workflow.compile()