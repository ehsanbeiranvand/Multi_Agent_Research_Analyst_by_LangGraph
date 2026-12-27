from core.state import create_initial_state

from workflows.research_graph import (
    build_research_graph,
)

from config.settings import (
    MAX_ITERATIONS,
    MAX_RESEARCH_ATTEMPTS,
)


# ==================================================
# Real Multi-Agent End-to-End Test
# ==================================================


def test_real_multi_agent_workflow(
    tmp_path,
    monkeypatch,
):

    # ----------------------------------------------
    # Step 1: Prepare Research Documents
    # ----------------------------------------------

    data_path = tmp_path / "data"

    data_path.mkdir()

    document = data_path / "privacy.txt"

    document.write_text(
        "Local LLMs improve data privacy because "
        "sensitive information remains on local systems.",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)

    # ----------------------------------------------
    # Step 2: Create Initial State
    # ----------------------------------------------

    question = (
        "How do local LLMs improve data privacy?"
    )

    initial_state = create_initial_state(
        question
    )

    # ----------------------------------------------
    # Step 3: Build Real Multi-Agent Graph
    # ----------------------------------------------

    graph = build_research_graph()

    # ----------------------------------------------
    # Step 4: Execute Real Workflow
    # ----------------------------------------------

    print("\n" + "=" * 60)

    print("REAL MULTI-AGENT EXECUTION")

    print("=" * 60)

    print("\nQuestion:", question)

    result = graph.invoke(
        initial_state,
        config={
            "recursion_limit": 50,
        },
    )

    # ----------------------------------------------
    # Step 5: Display Execution Results
    # ----------------------------------------------

    print("\n" + "=" * 60)

    print("EXECUTION RESULTS")

    print("=" * 60)

    print(
        "\nResearch Attempts:",
        result["research_attempts"],
    )

    print(
        "Review Iterations:",
        result["iteration"],
    )

    print(
        "Evidence Count:",
        len(result["evidence"]),
    )

    print(
        "Review Status:",
        result["review_status"],
    )

    print(
        "Next Agent:",
        result["next_agent"],
    )

    print(
        "Error:",
        result["error"],
    )

    print("\nEvidence:")

    for index, evidence in enumerate(
        result["evidence"],
        start=1,
    ):

        print(
            f"\n[E{index}]",
            evidence,
        )

    print("\nDraft Report:")

    print(result["draft_report"])

    print("\nReview Feedback:")

    print(result["review_feedback"])

    print("\nFinal Report:")

    print(result["final_report"])

    # ----------------------------------------------
    # Step 6: Validate Final Results
    # ----------------------------------------------

    assert result["error"] is None

    assert result["next_agent"] == "finish"

    assert result["review_status"] == "approved"

    assert result["final_report"].strip()

    assert result["evidence"]

    assert "[E1]" in result["final_report"]

    assert result["final_report"] == (
        result["draft_report"]
    )

    assert (
        1
        <= result["research_attempts"]
        <= MAX_RESEARCH_ATTEMPTS
    )

    assert (
        1
        <= result["iteration"]
        <= MAX_ITERATIONS
    )