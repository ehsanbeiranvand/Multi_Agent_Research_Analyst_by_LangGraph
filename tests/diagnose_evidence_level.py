from agents.reviewer_agent import ask_binary


# ==================================================
# Atomic Requirements
# ==================================================

REQUIREMENTS = {
    "benefit": "What is a benefit of local LLMs?",
    "limitation": "What is a limitation of local LLMs?",
}


# ==================================================
# Independent Evidence
# ==================================================

EVIDENCE = {
    "E1": (
        "Local LLMs can operate without an internet "
        "connection after the model is installed."
    ),

    "E2": (
        "Local LLMs improve data privacy because "
        "sensitive information remains on local systems."
    ),

    "E3": (
        "Local LLMs require hardware resources "
        "such as RAM."
    ),

    "E4": (
        "Solar panels convert sunlight into electricity."
    ),
}


# ==================================================
# Expected Evaluation Matrix
# ==================================================

EXPECTED = {
    "benefit": {
        "E1": "YES",
        "E2": "YES",
        "E3": "NO",
        "E4": "NO",
    },

    "limitation": {
        "E1": "NO",
        "E2": "NO",
        "E3": "YES",
        "E4": "NO",
    },
}


# ==================================================
# Independent Evidence Evaluation
# ==================================================

def evaluate_evidence(requirement, content):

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

def evaluate_scenario(results, evidence_ids):

    return all(
        any(
            results[requirement][evidence_id] == "YES"
            for evidence_id in evidence_ids
        )
        for requirement in REQUIREMENTS
    )


# ==================================================
# Run Diagnostics
# ==================================================

def run_diagnostics():

    results = {}

    atomic_passed = 0

    print("\n" + "=" * 60)

    print("EVIDENCE-LEVEL ATOMIC DIAGNOSTICS")

    print("=" * 60)

    for name, requirement in REQUIREMENTS.items():

        results[name] = {}

        for evidence_id, content in EVIDENCE.items():

            actual = evaluate_evidence(
                requirement,
                content,
            )

            expected = EXPECTED[name][evidence_id]

            results[name][evidence_id] = actual

            success = actual == expected

            if success:
                atomic_passed += 1

            print(f"\nRequirement: {name}")

            print(f"Evidence: {evidence_id}")

            print(f"Expected: {expected}")

            print(f"Actual: {actual}")

            print(
                "Result:",
                "PASS" if success else "FAIL",
            )

    # ==============================================
    # Scenario Aggregation
    # ==============================================

    scenarios = [

        (
            "Complete Evidence",
            ["E1", "E2", "E3"],
            True,
        ),

        (
            "Benefits Only",
            ["E1", "E2"],
            False,
        ),

        (
            "Limitation Only",
            ["E3"],
            False,
        ),

        (
            "Unrelated Evidence",
            ["E4"],
            False,
        ),

        (
            "Complete Evidence With Noise",
            ["E1", "E2", "E3", "E4"],
            True,
        ),

        (
            "Empty Evidence",
            [],
            False,
        ),

    ]

    scenario_passed = 0

    print("\n" + "=" * 60)

    print("SCENARIO AGGREGATION")

    print("=" * 60)

    for name, evidence_ids, expected in scenarios:

        actual = evaluate_scenario(
            results,
            evidence_ids,
        )

        success = actual == expected

        if success:
            scenario_passed += 1

        print(f"\nScenario: {name}")

        print(f"Expected: {expected}")

        print(f"Actual: {actual}")

        print(
            "Result:",
            "PASS" if success else "FAIL",
        )

    print("\n" + "=" * 60)

    print(
        f"ATOMIC TESTS: "
        f"{atomic_passed}/8 PASSED"
    )

    print(
        f"SCENARIO TESTS: "
        f"{scenario_passed}/6 PASSED"
    )

    print("=" * 60)


if __name__ == "__main__":

    run_diagnostics()