import re

from tests.diagnose_question_decomposition import (
    decompose_question,
)

from tests.diagnose_atomic_report_coverage import (
    evaluate_segment,
)


# ==================================================
# Research Question
# ==================================================

QUESTION = (
    "What are the benefits and limitations "
    "of local LLMs?"
)


# ==================================================
# Citation-Aware Report Segmentation
# ==================================================

def segment_report(report):

    # Insert boundaries after citation groups
    marked_report = re.sub(
        r"((?:\[E\d+\][ \t]*)+)",
        r"\1\n",
        report,
    )

    # Remove citations
    cleaned_report = re.sub(
        r"\[E\d+\]",
        "",
        marked_report,
    )

    # Split into candidate segments
    raw_segments = re.split(
        r"(?<=[.!?؟])\s+|\n+",
        cleaned_report,
    )

    segments = []

    for segment in raw_segments:

        # Remove leading and trailing separators
        segment = segment.strip(
            " \t\r\n,;،؛"
        )

        # Normalize whitespace
        segment = re.sub(
            r"\s+",
            " ",
            segment,
        )

        # Remove spaces before punctuation
        segment = re.sub(
            r"\s+([.,!?;:،؛؟])",
            r"\1",
            segment,
        )

        # Ignore punctuation-only fragments
        if not re.search(r"\w", segment):

            continue

        # Normalize sentence ending
        if not segment.endswith(
            (".", "!", "?", "؟")
        ):

            segment += "."

        segments.append(segment)

    return segments


# ==================================================
# Atomic Coverage Verification
# ==================================================

def evaluate_coverage(
    requirements,
    segments,
    cache,
):

    if not requirements or not segments:

        return False, {}

    results = {}

    for requirement in requirements:

        covered = False

        for segment in segments:

            key = (
                requirement,
                segment,
            )

            if key not in cache:

                cache[key] = evaluate_segment(
                    requirement,
                    segment,
                )

            answer = cache[key]

            print(f"\nRequirement: {requirement}")

            print(f"Segment: {segment}")

            print(f"Answer: {answer}")

            if answer == "YES":

                covered = True

                break

        results[requirement] = covered

    return all(results.values()), results


# ==================================================
# Original Failed PDF Report
# ==================================================

ORIGINAL_PDF_REPORT = (
    "Local LLMs can operate without an internet "
    "connection after the model is installed [E1], "
    "improving data privacy by keeping sensitive "
    "information on local systems [E2], "
    "and they require hardware resources "
    "like RAM [E3]."
)


# ==================================================
# Negative Cases
# ==================================================

BENEFITS_ONLY = (
    "Local LLMs can operate without an internet "
    "connection after the model is installed [E1], "
    "improving data privacy by keeping sensitive "
    "information on local systems [E2]."
)


LIMITATION_ONLY = (
    "Local LLMs require hardware resources "
    "such as RAM [E3]."
)


UNRELATED_REPORT = (
    "Solar panels convert sunlight "
    "into electricity."
)


# ==================================================
# Diagnostic Cases
# ==================================================

CASES = [

    (
        "Original Failed PDF Report",
        ORIGINAL_PDF_REPORT,
        True,
    ),

    (
        "Benefits Only",
        BENEFITS_ONLY,
        False,
    ),

    (
        "Limitation Only",
        LIMITATION_ONLY,
        False,
    ),

    (
        "Unrelated Report",
        UNRELATED_REPORT,
        False,
    ),

]


# ==================================================
# Run Diagnostics
# ==================================================

def run_diagnostics():

    requirements = decompose_question(
        QUESTION
    )

    cache = {}

    passed = 0

    print("\n" + "=" * 60)

    print("CITATION-AWARE SEGMENTATION")

    print("=" * 60)

    print("\nQuestion:")

    print(QUESTION)

    print("\nExtracted Requirements:")

    for index, requirement in enumerate(
        requirements,
        start=1,
    ):

        print(f"{index}. {requirement}")

    for name, report, expected in CASES:

        print("\n" + "-" * 60)

        print(f"Scenario: {name}")

        print("\nOriginal Report:")

        print(report)

        segments = segment_report(report)

        print("\nExtracted Segments:")

        for index, segment in enumerate(
            segments,
            start=1,
        ):

            print(f"S{index}: {segment}")

        actual, details = evaluate_coverage(
            requirements,
            segments,
            cache,
        )

        success = actual == expected

        if success:

            passed += 1

        print("\nCoverage Details:")

        for requirement, covered in details.items():

            print(f"{requirement}: {covered}")

        print(f"\nExpected: {expected}")

        print(f"Actual: {actual}")

        print(
            "Result:",
            "PASS" if success else "FAIL",
        )

    print("\n" + "=" * 60)

    print(
        f"SCENARIO TESTS: "
        f"{passed}/{len(CASES)} PASSED"
    )

    print(
        f"Unique Atomic LLM Calls: {len(cache)}"
    )

    print(
        f"Total LLM Calls: {len(cache) + 1}"
    )

    print("=" * 60)


if __name__ == "__main__":

    run_diagnostics()