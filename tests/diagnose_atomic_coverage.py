from agents.reviewer_agent import ask_binary


# ==================================================
# Atomic Requirements
# ==================================================

REQUIREMENTS = [
    "What is a benefit of local LLMs?",
    "What is a limitation of local LLMs?",
]


# ==================================================
# Test Data
# ==================================================

COMPLETE_EVIDENCE = (
    "Local LLMs can operate without an internet "
    "connection after the model is installed.\n\n"

    "Local LLMs improve data privacy because "
    "sensitive information remains on local systems.\n\n"

    "Local LLMs require hardware resources "
    "such as RAM."
)


INCOMPLETE_EVIDENCE = (
    "Local LLMs improve data privacy because "
    "sensitive information remains on local systems."
)


COMPLETE_REPORT = (
    "Local LLMs can operate without an internet "
    "connection after the model is installed, "
    "improving data privacy by keeping sensitive "
    "information on local systems, "
    "and they require hardware resources like RAM."
)


PARTIAL_REPORT = (
    "Local LLMs improve data privacy "
    "and can operate without an internet connection "
    "after installation."
)


UNRELATED_REPORT = (
    "Solar panels convert sunlight into electricity."
)


# ==================================================
# Atomic Evaluation
# ==================================================

def evaluate_requirement(requirement, content):

    prompt = f"""
Text:
{content}

Question:
{requirement}

Can this question be answered using the text?

Answer only YES or NO.
"""

    return ask_binary(prompt)


# ==================================================
# Deterministic Aggregation
# ==================================================

def evaluate_all_requirements(content):

    results = []

    for requirement in REQUIREMENTS:

        answer = evaluate_requirement(
            requirement,
            content,
        )

        results.append(answer)

    overall = (
        "YES"
        if all(answer == "YES" for answer in results)
        else "NO"
    )

    return results, overall


# ==================================================
# Run Diagnostics
# ==================================================

def run_diagnostics():

    cases = [

        (
            "Complete Evidence",
            COMPLETE_EVIDENCE,
            ["YES", "YES"],
            "YES",
        ),

        (
            "Incomplete Evidence",
            INCOMPLETE_EVIDENCE,
            ["YES", "NO"],
            "NO",
        ),

        (
            "Complete Report",
            COMPLETE_REPORT,
            ["YES", "YES"],
            "YES",
        ),

        (
            "Partial Report",
            PARTIAL_REPORT,
            ["YES", "NO"],
            "NO",
        ),

        (
            "Unrelated Report",
            UNRELATED_REPORT,
            ["NO", "NO"],
            "NO",
        ),

    ]

    atomic_passed = 0

    scenario_passed = 0

    print("\n" + "=" * 60)

    print("ATOMIC COVERAGE DIAGNOSTICS")

    print("=" * 60)

    for name, content, expected, expected_overall in cases:

        actual, overall = evaluate_all_requirements(
            content
        )

        print(f"\nScenario: {name}")

        for index, requirement in enumerate(
            REQUIREMENTS
        ):

            success = (
                actual[index] == expected[index]
            )

            if success:
                atomic_passed += 1

            print(f"\nRequirement: {requirement}")

            print(f"Expected: {expected[index]}")

            print(f"Actual: {actual[index]}")

            print(
                "Result:",
                "PASS" if success else "FAIL",
            )

        scenario_success = (
            actual == expected
            and overall == expected_overall
        )

        if scenario_success:
            scenario_passed += 1

        print(f"\nExpected Overall: {expected_overall}")

        print(f"Actual Overall: {overall}")

        print(
            "Scenario Result:",
            "PASS" if scenario_success else "FAIL",
        )

        print("-" * 60)

    print("\n" + "=" * 60)

    print(
        f"ATOMIC TESTS: "
        f"{atomic_passed}/10 PASSED"
    )

    print(
        f"SCENARIO TESTS: "
        f"{scenario_passed}/5 PASSED"
    )

    print("=" * 60)


if __name__ == "__main__":

    run_diagnostics()