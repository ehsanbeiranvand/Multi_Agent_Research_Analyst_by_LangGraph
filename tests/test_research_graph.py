import pytest

from langgraph.graph import START, END

from core.state import create_initial_state

from workflows.research_graph import (
    build_research_graph,
    route_next_agent,
)


# ==================================================
# Graph Fixture
# ==================================================


@pytest.fixture(scope="module")
def compiled_graph():

    return build_research_graph()


@pytest.fixture(scope="module")
def graph_structure(compiled_graph):

    return compiled_graph.get_graph()


# ==================================================
# Test 1: Graph Compilation
# ==================================================


def test_graph_compilation(compiled_graph):

    assert compiled_graph is not None

    assert callable(compiled_graph.invoke)


# ==================================================
# Test 2: Agent Nodes
# ==================================================


def test_agent_nodes(graph_structure):

    expected_nodes = {
        START,
        "supervisor",
        "research",
        "analyst",
        "reviewer",
        END,
    }

    actual_nodes = set(
        graph_structure.nodes.keys()
    )

    assert actual_nodes == expected_nodes


# ==================================================
# Test 3: Entry Point
# ==================================================


def test_entry_point(graph_structure):

    start_edges = [
        edge.target
        for edge in graph_structure.edges
        if edge.source == START
    ]

    assert start_edges == ["supervisor"]


# ==================================================
# Test 4: Conditional Edges
# ==================================================


def test_conditional_edges(graph_structure):

    supervisor_edges = {
        edge.target
        for edge in graph_structure.edges
        if edge.source == "supervisor"
        and edge.conditional
    }

    expected_targets = {
        "research",
        "analyst",
        "reviewer",
        END,
    }

    assert supervisor_edges == expected_targets


# ==================================================
# Test 5: Return Edges
# ==================================================


def test_return_edges(graph_structure):

    return_edges = {
        (edge.source, edge.target)
        for edge in graph_structure.edges
        if edge.source in {
            "research",
            "analyst",
            "reviewer",
        }
    }

    expected_edges = {
        ("research", "supervisor"),
        ("analyst", "supervisor"),
        ("reviewer", "supervisor"),
    }

    assert return_edges == expected_edges


# ==================================================
# Test 6: No Unexpected Edges
# ==================================================


def test_no_unexpected_edges(graph_structure):

    actual_edges = {
        (edge.source, edge.target)
        for edge in graph_structure.edges
    }

    expected_edges = {
        (START, "supervisor"),

        ("supervisor", "research"),

        ("supervisor", "analyst"),

        ("supervisor", "reviewer"),

        ("supervisor", END),

        ("research", "supervisor"),

        ("analyst", "supervisor"),

        ("reviewer", "supervisor"),
    }

    assert actual_edges == expected_edges

    assert len(graph_structure.edges) == 8


# ==================================================
# Tests 7-10: Routing Function
# ==================================================


@pytest.mark.parametrize(
    "next_agent",
    [
        "research",
        "analyst",
        "reviewer",
        "finish",
    ],
)
def test_route_next_agent(next_agent):

    state = create_initial_state(
        "Test research question"
    )

    state["next_agent"] = next_agent

    result = route_next_agent(state)

    assert result == next_agent