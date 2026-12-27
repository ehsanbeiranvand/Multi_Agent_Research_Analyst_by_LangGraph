import pymupdf

from core.state import create_initial_state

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
    "What are the benefits and limitations "
    "of local LLMs?"
)


# ==================================================
# PDF Page Contents
# ==================================================


PDF_PAGES = [

    (
        "Local LLMs improve data privacy "
        "because sensitive information "
        "remains on local systems."
    ),

    (
        "Local LLMs require hardware "
        "resources such as RAM."
    ),

    (
        "Local LLMs can operate without "
        "an internet connection after "
        "the model is installed."
    ),

]


# ==================================================
# Create Test PDF
# ==================================================


def create_test_pdf(file_path):

    with pymupdf.open() as document:

        for content in PDF_PAGES:

            page = document.new_page()

            page.insert_textbox(
                pymupdf.Rect(
                    50, 50, 550, 750
                ),
                content,
                fontsize=12,
            )

        document.save(file_path)


# ==================================================
# Real PDF Multi-Agent Workflow
# ==================================================


def test_pdf_multi_agent_workflow(
    tmp_path,
    monkeypatch,
):

    # ----------------------------------------------
    # Step 1: Prepare PDF Document
    # ----------------------------------------------

    data_path = tmp_path / "data"

    data_path.mkdir()

    pdf_path = data_path / "research.pdf"

    create_test_pdf(pdf_path)

    monkeypatch.chdir(tmp_path)

    # ----------------------------------------------
    # Step 2: Initialize State
    # ----------------------------------------------

    initial_state = create_initial_state(
        QUESTION
    )

    # ----------------------------------------------
    # Step 3: Build Workflow
    # ----------------------------------------------

    graph = build_research_graph()

    print("\n" + "=" * 60)

    print("PDF MULTI-AGENT EXECUTION")

    print("=" * 60)

    print("\nQuestion:")

    print(QUESTION)

    # ----------------------------------------------
    # Step 4: Execute Workflow
    # ----------------------------------------------

    result = graph.invoke(
        initial_state,
        config={
            "recursion_limit": 50,
        },
    )

    # ----------------------------------------------
    # Step 5: Display Results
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

    assert len(result["evidence"]) == 3

    # ----------------------------------------------
    # Step 7: Source Assertions
    # ----------------------------------------------

    retrieved_sources = {
        item["source"]
        for item in result["evidence"]
    }

    assert retrieved_sources == {
        "research.pdf"
    }

    # ----------------------------------------------
    # Step 8: Page-Level Assertions
    # ----------------------------------------------

    retrieved_pages = {
        item["page"]
        for item in result["evidence"]
    }

    assert retrieved_pages == {
        1, 2, 3
    }

    # ----------------------------------------------
    # Step 9: Report Assertions
    # ----------------------------------------------

    final_report = result["final_report"]

    assert final_report.strip()

    assert final_report == result["draft_report"]

    normalized_report = final_report.lower()

    assert "privacy" in normalized_report

    assert "ram" in normalized_report

    assert "internet" in normalized_report

    # ----------------------------------------------
    # Step 10: Citation Assertions
    # ----------------------------------------------

    citation_result = validate_citations(
        final_report,
        result["evidence"],
    )

    assert citation_result["is_valid"]

    cited_pages = {
        result["evidence"][
            int(citation) - 1
        ]["page"]
        for citation in citation_result["citations"]
    }

    assert cited_pages == {
        1, 2, 3
    }

    print("\nRetrieved Pages:")

    print(retrieved_pages)

    print("\nCited Pages:")

    print(cited_pages)