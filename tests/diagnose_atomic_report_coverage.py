import re

from agents.reviewer_agent import ask_binary

from tests.diagnose_question_decomposition import (
    decompose_question,
)


QUESTION = (
    "What are the benefits and limitations "
    "of local LLMs?"
)


# ==================================================
# Report Segmentation
# ==================================================

def segment_report(report):

    # Remove evidence citations
    cleaned_report = re.sub(
        r"\[E\d+\]",
        "",
        report,
    )

    # Remove unnecessary spaces before punctuation
    cleaned_report = re.sub(
        r"[ \t]+([.,!?;:،؛؟])",
        r"\1",
        cleaned_report,
    )

    # Normalize horizontal whitespace
    cleaned_report = re.sub(
        r"[ \t]+",
        " ",
        cleaned_report,
    )

    # Split report into independent segments
    segments = re.split(
        r"(?<=[.!?؟])\s+|\n+",
        cleaned_report,
    )

    return [
        segment.strip()
        for segment in segments
        if segment.strip()
    ]

# ==================================================
# Atomic Coverage Evaluation
# ==================================================

def evaluate_segment(requirement, segment):

    prompt = f"""
Text:
{segment}

Question:
{requirement}

Can this question be answered using the text?

Answer only YES or NO.
"""

    return ask_binary(prompt)


# ==================================================
# Deterministic Coverage Aggregation
# ==================================================

def evaluate_report_coverage(
    requirements,
    report,
    cache,
):

    segments = segment_report(report)

    if not requirements or not segments:

        return False, {}

    results = {}

    for requirement in requirements:

        covered = False

        for segment in segments:

            cache_key = (
                requirement,
                segment,
            )

            if cache_key not in cache:

                cache[cache_key] = (
                    evaluate_segment(
                        requirement,
                        segment,
                    )
                )

            answer = cache[cache_key]

            print(
                f"\nRequirement: {requirement}"
            )

            print(
                f"Segment: {segment}"
            )

            print(
                f"Answer: {answer}"
            )

            if answer == "YES":

                covered = True

                break

        results[requirement] = covered

    overall = all(results.values())

    return overall, results


# ==================================================
# Diagnostic Reports
# ==================================================

BENEFIT_1 = (
    "Local LLMs can operate without an internet "
    "connection after installation [E1]."
)


BENEFIT_2 = (
    "Local LLMs improve data privacy because "
    "sensitive information remains on local "
    "systems [E2]."
)


LIMITATION = (
    "Local LLMs require hardware resources "
    "such as RAM [E3]."
)


UNRELATED = (
    "Solar panels convert sunlight "
    "into electricity."
)


CASES = [

    (
        "Complete Report",
        f"{BENEFIT_1}\n{BENEFIT_2}\n{LIMITATION}",
        True,
    ),

    (
        "Benefits Only",
        f"{BENEFIT_1}\n{BENEFIT_2}",
        False,
    ),

    (
        "Limitation Only",
        LIMITATION,
        False,
    ),

    (
        "Unrelated Report",
        UNRELATED,
        False,
    ),

    (
        "Complete Report With Noise",
        (
            f"{UNRELATED}\n"
            f"{BENEFIT_1}\n"
            f"{BENEFIT_2}\n"
            f"{LIMITATION}"
        ),
        True,
    ),

]


# ==================================================
# Run Diagnostics
# ==================================================

def run_diagnostics():

    requirements = decompose_question(
        QUESTION
    )

    print("\n" + "=" * 60)

    print("ATOMIC REPORT COVERAGE DIAGNOSTICS")

    print("=" * 60)

    print("\nQuestion:")

    print(QUESTION)

    print("\nExtracted Requirements:")

    for index, requirement in enumerate(
        requirements,
        start=1,
    ):

        print(f"{index}. {requirement}")

    cache = {}

    passed = 0

    for name, report, expected in CASES:

        print("\n" + "-" * 60)

        print(f"Scenario: {name}")

        actual, details = (
            evaluate_report_coverage(
                requirements,
                report,
                cache,
            )
        )

        success = actual == expected

        if success:

            passed += 1

        print("\nCoverage Details:")

        for requirement, covered in details.items():

            print(
                f"{requirement}: {covered}"
            )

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