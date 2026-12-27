from pathlib import Path
from datetime import datetime
from uuid import uuid4
import re

from core.state import create_initial_state
from workflows.research_graph import build_research_graph


# ==================================================
# Application Configuration
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

REPORTS_DIR = BASE_DIR / "reports"


# ==================================================
# Application Banner
# ==================================================

def print_banner():

    print("\n" + "=" * 65)

    print("MULTI-AGENT RESEARCH ANALYST")

    print("Powered by LangGraph and Local LLM")

    print("=" * 65)

    print("Agents:")

    print("  1. Supervisor Agent")

    print("  2. Research Agent")

    print("  3. Analyst Agent")

    print("  4. Reviewer Agent")

    print("\nType 'exit' to close the application.")

    print("=" * 65)


# ==================================================
# Check Available Documents
# ==================================================

def check_documents():

    if not DATA_DIR.is_dir():

        print("\nERROR: Data directory not found.")

        return False

    documents = [

        file

        for file in DATA_DIR.iterdir()

        if file.is_file()

        and file.suffix.lower() in {".pdf", ".txt"}

    ]

    if not documents:

        print("\nNo research documents found.")

        print("Add PDF or TXT files to the data directory.")

        return False

    print("\nAvailable Documents:")

    for index, file in enumerate(
        sorted(documents),
        start=1,
    ):

        print(f"{index}. {file.name}")

    print(f"\nTotal Documents: {len(documents)}")

    return True


# ==================================================
# Extract Cited Sources
# ==================================================

def extract_cited_sources(state):

    report = state["final_report"]

    evidence = state["evidence"]

    citation_ids = sorted(

        {

            int(value)

            for value in re.findall(
                r"\[E(\d+)\]",
                report,
            )

        }

    )

    sources = []

    for citation_id in citation_ids:

        if 1 <= citation_id <= len(evidence):

            item = evidence[citation_id - 1]

            sources.append({

                "citation": f"E{citation_id}",

                "source": item["source"],

                "page": item["page"],

            })

    return sources


# ==================================================
# Display Execution Results
# ==================================================

def display_results(state):

    print("\n" + "=" * 65)

    print("EXECUTION RESULTS")

    print("=" * 65)

    print(
        "Research Attempts:",
        state["research_attempts"],
    )

    print(
        "Review Iterations:",
        state["iteration"],
    )

    print(
        "Evidence Count:",
        len(state["evidence"]),
    )

    print(
        "Review Status:",
        state["review_status"],
    )

    if state["error"]:

        print("\nERROR:")

        print(state["error"])

        return False

    if state["review_status"] != "approved":

        print("\nReport was not approved.")

        print(state["review_feedback"])

        return False

    if not state["final_report"].strip():

        print("\nNo final report available.")

        return False

    print("\n" + "=" * 65)

    print("FINAL RESEARCH REPORT")

    print("=" * 65)

    print("\n" + state["final_report"])

    print("\n" + "-" * 65)

    print("CITED SOURCES")

    print("-" * 65)

    for source in extract_cited_sources(state):

        page = (

            source["page"]

            if source["page"] is not None

            else "N/A"

        )

        print(
            f"[{source['citation']}] "
            f"{source['source']} | "
            f"Page: {page}"
        )

    return True


# ==================================================
# Save Approved Research Report
# ==================================================

def save_report(state):

    if (

        state["error"]

        or state["review_status"] != "approved"

        or not state["final_report"].strip()

    ):

        raise ValueError(
            "Only approved reports can be saved."
        )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    unique_id = uuid4().hex[:8]

    file_path = REPORTS_DIR / (
        f"research_report_{timestamp}_{unique_id}.md"
    )

    lines = [

        "# Research Report",

        "",

        "## Research Question",

        "",

        state["question"],

        "",

        "## Final Report",

        "",

        state["final_report"],

        "",

        "## Cited Sources",

        "",

    ]

    for source in extract_cited_sources(state):

        page = (

            source["page"]

            if source["page"] is not None

            else "N/A"

        )

        lines.append(

            f"- [{source['citation']}] "
            f"{source['source']} — Page: {page}"

        )

    lines.extend([

        "",

        "## Execution Metadata",

        "",

        f"- Review Status: {state['review_status']}",

        f"- Research Attempts: {state['research_attempts']}",

        f"- Review Iterations: {state['iteration']}",

        f"- Evidence Count: {len(state['evidence'])}",

        "",

    ])

    file_path.write_text(

        "\n".join(lines),

        encoding="utf-8",

    )

    return file_path


# ==================================================
# Execute Research Workflow
# ==================================================

def run_research(graph, question):

    state = create_initial_state(question)

    result = graph.invoke(

        state,

        config={

            "recursion_limit": 50,

        },

    )

    return result


# ==================================================
# Main Application
# ==================================================

def main():

    print_banner()

    if Path.cwd().resolve() != BASE_DIR:

        print("\nRun the application from the project root.")

        return

    if not check_documents():

        return

    graph = build_research_graph()

    while True:

        try:

            print("\n" + "=" * 65)

            question = input(
                "\nEnter research question: "
            ).strip()

            if question.lower() in {

                "exit",

                "quit",

                "خروج",

            }:

                print("\nApplication closed.")

                break

            if not question:

                print("\nQuestion cannot be empty.")

                continue

            print("\nResearch workflow started...")

            print("Please wait.\n")

            result = run_research(

                graph,

                question,

            )

            approved = display_results(result)

            if approved:

                file_path = save_report(result)

                print("\nReport saved successfully:")

                print(file_path)

        except (KeyboardInterrupt, EOFError):

            print("\nApplication closed.")

            break

        except Exception as exc:

            print("\nApplication Error:")

            print(str(exc))


if __name__ == "__main__":

    main()