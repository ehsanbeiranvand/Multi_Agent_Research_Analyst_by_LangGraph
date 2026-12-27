from core.state import create_initial_state

from workflows.research_graph import (
    build_research_graph,
)


# ==================================================
# Persian Test Data
# ==================================================


QUESTION = (
    "مدل‌های زبانی محلی چگونه به حفظ "
    "حریم خصوصی اطلاعات کمک می‌کنند؟"
)


SOURCE_CONTENT = (
    "مدل‌های زبانی محلی با نگهداری اطلاعات "
    "حساس در سیستم‌های محلی به حفظ "
    "حریم خصوصی کمک می‌کنند."
)


# ==================================================
# Real Persian Multi-Agent Test
# ==================================================


def test_persian_multi_agent_workflow(
    tmp_path,
    monkeypatch,
):

    # ----------------------------------------------
    # Prepare Local Persian Document
    # ----------------------------------------------

    data_path = tmp_path / "data"

    data_path.mkdir()

    document = data_path / "privacy_fa.txt"

    document.write_text(
        SOURCE_CONTENT,
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)

    # ----------------------------------------------
    # Initialize State
    # ----------------------------------------------

    initial_state = create_initial_state(
        QUESTION
    )

    # ----------------------------------------------
    # Build LangGraph Workflow
    # ----------------------------------------------

    graph = build_research_graph()

    print("\n" + "=" * 60)

    print("PERSIAN MULTI-AGENT EXECUTION")

    print("=" * 60)

    print("\nQuestion:")

    print(QUESTION)

    # ----------------------------------------------
    # Execute Real Multi-Agent System
    # ----------------------------------------------

    result = graph.invoke(
        initial_state,
        config={
            "recursion_limit": 50,
        },
    )

    # ----------------------------------------------
    # Execution Results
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

    for index, item in enumerate(
        result["evidence"],
        start=1,
    ):

        print(f"\n[E{index}]")

        print(item)

    print("\nDraft Report:")

    print(result["draft_report"])

    print("\nReview Feedback:")

    print(result["review_feedback"])

    print("\nFinal Report:")

    print(result["final_report"])

    # ----------------------------------------------
    # Assertions
    # ----------------------------------------------

    assert result["error"] is None

    assert result["next_agent"] == "finish"

    assert result["review_status"] == "approved"

    assert len(result["evidence"]) >= 1

    final_report = result["final_report"]

    assert final_report.strip()

    assert "[E1]" in final_report

    assert "حریم خصوصی" in final_report

    assert "محلی" in final_report

    assert final_report == result["draft_report"]