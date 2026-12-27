from agents.reviewer_agent import (
    ask_binary,
    check_evidence,
    check_question,
    prepare_report,
)


QUESTION = (
    "What are the benefits and limitations "
    "of local LLMs?"
)


EVIDENCE = (
    "Local LLMs can operate without an internet "
    "connection after the model is installed.\n\n"

    "Local LLMs improve data privacy because "
    "sensitive information remains on local systems.\n\n"

    "Local LLMs require hardware resources "
    "such as RAM."
)


ORIGINAL_REPORT = (
    "Local LLMs can operate without an internet "
    "connection after the model is installed [E1], "
    "improving data privacy by keeping sensitive "
    "information on local systems [E2], "
    "and they require hardware resources "
    "like RAM [E3]."
)


STRUCTURED_REPORT = (
    "Benefits:\n"
    "- Local LLMs can operate without an internet "
    "connection after the model is installed [E1].\n"
    "- Local LLMs improve data privacy because "
    "sensitive information remains on local systems [E2].\n\n"

    "Limitations:\n"
    "- Local LLMs require hardware resources "
    "such as RAM [E3]."
)


def run_diagnostics():

    results = {}

    # ==========================================
    # Diagnostic 1: Current Evidence Evaluation
    # ==========================================

    results["current_evidence_check"] = (
        check_evidence(
            QUESTION,
            EVIDENCE,
        )
    )

    # ==========================================
    # Diagnostic 2: Improved Evidence Evaluation
    # ==========================================

    improved_prompt = f"""
Evidence:
{EVIDENCE}

Question:
{QUESTION}

Determine whether the supplied evidence is
sufficient to provide a meaningful answer
to the question.

A complete encyclopedia-style answer is
not required.

For a question asking about benefits and
limitations, the evidence must support at
least one benefit and one limitation.

Do not require information beyond the
scope of the question.

If the evidence supports a meaningful
answer to all essential parts of the
question, answer YES.

Otherwise, answer NO.

Answer only YES or NO.
"""

    results["improved_evidence_check"] = (
        ask_binary(improved_prompt)
    )

    # ==========================================
    # Diagnostic 3: Original Report Coverage
    # ==========================================

    results["original_report_coverage"] = (
        check_question(
            QUESTION,
            prepare_report(ORIGINAL_REPORT),
        )
    )

    # ==========================================
    # Diagnostic 4: Structured Report Coverage
    # ==========================================

    results["structured_report_coverage"] = (
        check_question(
            QUESTION,
            prepare_report(STRUCTURED_REPORT),
        )
    )

    # ==========================================
    # Display Results
    # ==========================================

    print("\n" + "=" * 60)

    print("PDF REVIEWER SEMANTIC DIAGNOSTICS")

    print("=" * 60)

    for name, answer in results.items():

        print(f"{name}: {answer}")

    print("\nOriginal Report:")

    print(ORIGINAL_REPORT)

    print("\nStructured Report:")

    print(STRUCTURED_REPORT)


if __name__ == "__main__":

    run_diagnostics()