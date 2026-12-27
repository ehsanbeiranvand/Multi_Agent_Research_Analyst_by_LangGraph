from core.state import create_initial_state

from config.settings import (
    MAX_ITERATIONS,
    MAX_RESEARCH_ATTEMPTS,
)

from workflows.research_graph import (
    build_research_graph,
)

from agents.reviewer_agent import (
    validate_citations,
)


# ==================================================
# Research Question
# ==================================================


QUESTION = (
    "مزایا و محدودیت‌های مدل‌های زبانی محلی چیست؟"
)


# ==================================================
# Multi-Document Dataset
# ==================================================


DOCUMENTS = {

    "privacy.txt": (
        "یکی از مزایای مدل‌های زبانی محلی "
        "حفظ حریم خصوصی است، زیرا اطلاعات "
        "حساس در سیستم محلی باقی می‌مانند."
    ),

    "hardware.txt": (
        "یکی از محدودیت‌های مدل‌های زبانی محلی "
        "نیاز به منابع سخت‌افزاری مانند "
        "حافظه RAM است."
    ),

    "offline.txt": (
        "یکی از مزایای مدل‌های زبانی محلی "
        "امکان اجرا بدون اتصال به اینترنت "
        "پس از نصب مدل است."
    ),

}


# ==================================================
# Real Multi-Document Workflow
# ==================================================


def test_multi_document_workflow(
    tmp_path,
    monkeypatch,
):

    # ----------------------------------------------
    # Step 1: Prepare Documents
    # ----------------------------------------------

    data_path = tmp_path / "data"

    data_path.mkdir()

    for filename, content in DOCUMENTS.items():

        document = data_path / filename

        document.write_text(
            content,
            encoding="utf-8",
        )

    monkeypatch.chdir(tmp_path)

    # ----------------------------------------------
    # Step 2: Initialize Research State
    # ----------------------------------------------

    initial_state = create_initial_state(
        QUESTION
    )

    # ----------------------------------------------
    # Step 3: Build Workflow
    # ----------------------------------------------

    graph = build_research_graph()

    print("\n" + "=" * 60)

    print("MULTI-DOCUMENT RESEARCH EXECUTION")

    print("=" * 60)

    print("\nQuestion:")

    print(QUESTION)

    # ----------------------------------------------
    # Step 4: Execute Multi-Agent System
    # ----------------------------------------------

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

    print("\nRetrieved Evidence:")

    for index, item in enumerate(
        result["evidence"],
        start=1,
    ):

        print(f"\n[E{index}]")

        print("Source:", item["source"])

        print("Page:", item["page"])

        print("Content:", item["content"])

    print("\nDraft Report:")

    print(result["draft_report"])

    print("\nReview Feedback:")

    print(result["review_feedback"])

    print("\nFinal Report:")

    print(result["final_report"])

    # ----------------------------------------------
    # Step 6: Workflow Assertions
    # ----------------------------------------------

    assert result["error"] is None

    assert result["next_agent"] == "finish"

    assert result["review_status"] == "approved"

    assert (
        1 <= result["research_attempts"]
        <= MAX_RESEARCH_ATTEMPTS
    )

    assert (
        1 <= result["iteration"]
        <= MAX_ITERATIONS
    )

    # ----------------------------------------------
    # Step 7: Retrieval Assertions
    # ----------------------------------------------

    retrieved_sources = {
        item["source"]
        for item in result["evidence"]
    }

    assert retrieved_sources == set(
        DOCUMENTS.keys()
    )

    # ----------------------------------------------
    # Step 8: Final Report Assertions
    # ----------------------------------------------

    final_report = result["final_report"]

    assert final_report.strip()

    assert final_report == result["draft_report"]

    assert "حریم خصوصی" in final_report

    assert "سخت" in final_report

    assert "اینترنت" in final_report

    # ----------------------------------------------
    # Step 9: Citation Assertions
    # ----------------------------------------------

    citation_result = validate_citations(
        final_report,
        result["evidence"],
    )

    assert citation_result["is_valid"]

    cited_sources = {
        result["evidence"][int(citation) - 1]["source"]
        for citation in citation_result["citations"]
    }

    assert cited_sources == set(
        DOCUMENTS.keys()
    )

    print("\nRetrieved Sources:")

    print(retrieved_sources)

    print("\nCited Sources:")

    print(cited_sources)