import re

from core.state import create_initial_state

from agents.analyst_agent import analyst_agent

from agents.reviewer_agent import validate_citations

from tests.diagnose_question_decomposition import (
    decompose_question,
)

from tests.diagnose_atomic_report_coverage import (
    segment_report,
    evaluate_report_coverage,
)


# ==================================================
# Research Question
# ==================================================

QUESTION = (
    "What are the benefits and limitations "
    "of local LLMs?"
)


# ==================================================
# Original PDF Evidence
# ==================================================

EVIDENCE = [

    {
        "source": "research.pdf",
        "page": 3,
        "content": (
            "Local LLMs can operate without "
            "an internet connection after "
            "the model is installed."
        ),
    },

    {
        "source": "research.pdf",
        "page": 1,
        "content": (
            "Local LLMs improve data privacy "
            "because sensitive information "
            "remains on local systems."
        ),
    },

    {
        "source": "research.pdf",
        "page": 2,
        "content": (
            "Local LLMs require hardware "
            "resources such as RAM."
        ),
    },

]


# ==================================================
# Output Structure Validation
# ==================================================

def validate_output_structure(report):

    lines = [

        line.strip()

        for line in report.splitlines()

        if line.strip()

    ]

    errors = []

    if not lines:

        errors.append("Report is empty.")

    for index, line in enumerate(lines, start=1):

        citations = re.findall(
            r"\[E\d+\]",
            line,
        )

        if not citations:

            errors.append(
                f"Line {index}: Missing citation."
            )

        if len(citations) > 1:

            errors.append(
                f"Line {index}: Multiple citations."
            )

        if not re.search(
            r"\[E\d+\]\s*[.!?؟]?\s*$",
            line,
        ):

            errors.append(
                f"Line {index}: Citation is not "
                "at the end of the statement."
            )

    return {

        "is_valid": not errors,

        "lines": lines,

        "errors": errors,

    }


# ==================================================
# Run Diagnostics
# ==================================================

def run_diagnostics():

    print("\n" + "=" * 60)

    print("REAL LLM OUTPUT CONTRACT VALIDATION")

    print("=" * 60)

    # ----------------------------------------------
    # Create Research State
    # ----------------------------------------------

    state = create_initial_state(
        QUESTION
    )

    state["evidence"] = EVIDENCE

    print("\nResearch Question:")

    print(QUESTION)

    print("\nEvidence Count:", len(EVIDENCE))

    # ----------------------------------------------
    # Execute Real Analyst Agent
    # ----------------------------------------------

    result = analyst_agent(state)

    if result.get("error"):

        print("\nAnalyst Error:")

        print(result["error"])

        print("\nFINAL RESULT: FAIL")

        return

    report = result["draft_report"]

    print("\nGenerated Report:")

    print("-" * 60)

    print(report)

    print("-" * 60)

    # ----------------------------------------------
    # Validate Output Structure
    # ----------------------------------------------

    structure_result = (
        validate_output_structure(report)
    )

    print("\nStructure Validation:")

    for index, line in enumerate(
        structure_result["lines"],
        start=1,
    ):

        print(f"Line {index}: {line}")

    for error in structure_result["errors"]:

        print("ERROR:", error)

    structure_valid = (
        structure_result["is_valid"]
    )

    print(
        "\nStructure Result:",
        "PASS" if structure_valid else "FAIL",
    )

    # ----------------------------------------------
    # Validate Citations
    # ----------------------------------------------

    citation_result = validate_citations(
        report,
        EVIDENCE,
    )

    citations_valid = (
        citation_result["is_valid"]
    )

    print("\nCitation Validation:")

    print(citation_result)

    print(
        "Citation Result:",
        "PASS" if citations_valid else "FAIL",
    )

    # ----------------------------------------------
    # Decompose Research Question
    # ----------------------------------------------

    requirements = decompose_question(
        QUESTION
    )

    print("\nExtracted Requirements:")

    for index, requirement in enumerate(
        requirements,
        start=1,
    ):

        print(f"{index}. {requirement}")

    # ----------------------------------------------
    # Segment Generated Report
    # ----------------------------------------------

    segments = segment_report(report)

    print("\nExtracted Segments:")

    for index, segment in enumerate(
        segments,
        start=1,
    ):

        print(f"S{index}: {segment}")

    # ----------------------------------------------
    # Evaluate Atomic Report Coverage
    # ----------------------------------------------

    cache = {}

    coverage_valid, coverage_details = (
        evaluate_report_coverage(
            requirements,
            report,
            cache,
        )
    )

    print("\nCoverage Details:")

    for requirement, covered in (
        coverage_details.items()
    ):

        print(f"{requirement}: {covered}")

    # ----------------------------------------------
    # Final Results
    # ----------------------------------------------

    checks = {

        "Output Structure": structure_valid,

        "Citation Validation": citations_valid,

        "Atomic Report Coverage": coverage_valid,

    }

    print("\n" + "=" * 60)

    print("FINAL VALIDATION RESULTS")

    print("=" * 60)

    for name, passed in checks.items():

        print(
            f"{name}:",
            "PASS" if passed else "FAIL",
        )

    passed_count = sum(
        checks.values()
    )

    print(
        f"\nVALIDATION TESTS: "
        f"{passed_count}/{len(checks)} PASSED"
    )

    print(
        f"Unique Atomic LLM Calls: {len(cache)}"
    )

    print(
        f"Total LLM Calls: {len(cache) + 2}"
    )

    print(
        "\nFINAL RESULT:",
        "PASS" if all(checks.values()) else "FAIL",
    )

    print("=" * 60)


if __name__ == "__main__":

    run_diagnostics()