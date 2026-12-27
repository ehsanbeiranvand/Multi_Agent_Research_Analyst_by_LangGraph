from agents.reviewer_agent import ask_binary


# ==================================================
# Test Evidence
# ==================================================

IMPLICIT_EVIDENCE = (
    "Local LLMs require hardware resources "
    "such as RAM."
)


EXPLICIT_EVIDENCE = (
    "A limitation of local LLMs is their "
    "requirement for hardware resources "
    "such as RAM."
)


BENEFIT_ONLY_EVIDENCE = (
    "Local LLMs improve data privacy."
)


UNRELATED_EVIDENCE = (
    "Electric cars require batteries."
)


# ==================================================
# Basic Semantic Evaluation
# ==================================================

def evaluate(question, evidence):

    prompt = f"""
Text:
{evidence}

Question:
{question}

Can this question be answered using the text?

Answer only YES or NO.
"""

    return ask_binary(prompt)


# ==================================================
# Definition-Guided Evaluation
# ==================================================

def evaluate_with_definition(evidence):

    prompt = f"""
A limitation is a constraint, requirement,
dependency, or disadvantage that restricts
the use of something.

Text:
{evidence}

Does the text describe any constraint,
requirement, dependency, or disadvantage
of local LLMs?

Answer only YES or NO.
"""

    return ask_binary(prompt)


# ==================================================
# Run Diagnostics
# ==================================================

def run_diagnostics():

    cases = [

        (
            "Direct Fact Recognition",
            lambda: evaluate(
                "What hardware resources "
                "do local LLMs require?",
                IMPLICIT_EVIDENCE,
            ),
            "YES",
        ),

        (
            "Implicit Limitation Recognition",
            lambda: evaluate(
                "What is a limitation of local LLMs?",
                IMPLICIT_EVIDENCE,
            ),
            "YES",
        ),

        (
            "Explicit Limitation Recognition",
            lambda: evaluate(
                "What is a limitation of local LLMs?",
                EXPLICIT_EVIDENCE,
            ),
            "YES",
        ),

        (
            "Definition-Guided Recognition",
            lambda: evaluate_with_definition(
                IMPLICIT_EVIDENCE
            ),
            "YES",
        ),

        (
            "Negative Case - Benefit Only",
            lambda: evaluate_with_definition(
                BENEFIT_ONLY_EVIDENCE
            ),
            "NO",
        ),

        (
            "Negative Case - Unrelated Evidence",
            lambda: evaluate_with_definition(
                UNRELATED_EVIDENCE
            ),
            "NO",
        ),

    ]

    passed = 0

    print("\n" + "=" * 60)

    print("SEMANTIC INFERENCE DIAGNOSTICS")

    print("=" * 60)

    for name, evaluator, expected in cases:

        actual = evaluator()

        success = actual == expected

        if success:
            passed += 1

        print(f"\nTest: {name}")

        print(f"Expected: {expected}")

        print(f"Actual: {actual}")

        print(
            "Result:",
            "PASS" if success else "FAIL",
        )

    print("\n" + "=" * 60)

    print(f"TOTAL: {passed}/{len(cases)} PASSED")

    print("=" * 60)


if __name__ == "__main__":

    run_diagnostics()