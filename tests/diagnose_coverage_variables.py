from agents.reviewer_agent import ask_binary


# ==================================================
# Controlled Questions
# ==================================================

SINGULAR_QUESTION = (
    "What is a limitation of local LLMs?"
)

PLURAL_QUESTION = (
    "What are the limitations of local LLMs?"
)


# ==================================================
# Controlled Text
# ==================================================

CLEAN_TEXT = (
    "Local LLMs require hardware resources "
    "such as RAM."
)

EXTRA_SPACE_TEXT = (
    "Local LLMs require hardware resources "
    "such as RAM ."
)


# ==================================================
# Evaluation
# ==================================================

def evaluate(question, content):

    prompt = f"""
Text:
{content}

Question:
{question}

Can this question be answered using the text?

Answer only YES or NO.
"""

    return ask_binary(prompt)


# ==================================================
# Diagnostic Cases
# ==================================================

CASES = [

    (
        "Singular Question + Clean Text",
        SINGULAR_QUESTION,
        CLEAN_TEXT,
    ),

    (
        "Singular Question + Extra Space",
        SINGULAR_QUESTION,
        EXTRA_SPACE_TEXT,
    ),

    (
        "Plural Question + Clean Text",
        PLURAL_QUESTION,
        CLEAN_TEXT,
    ),

    (
        "Plural Question + Extra Space",
        PLURAL_QUESTION,
        EXTRA_SPACE_TEXT,
    ),

]


# ==================================================
# Run Diagnostics
# ==================================================

def run_diagnostics():

    results = {}

    print("\n" + "=" * 60)

    print("CONTROLLED VARIABLE DIAGNOSTICS")

    print("=" * 60)

    for name, question, content in CASES:

        actual = evaluate(
            question,
            content,
        )

        results[name] = actual

        print(f"\nTest: {name}")

        print(f"Question: {question}")

        print(f"Text: {repr(content)}")

        print(f"Actual: {actual}")

        print("-" * 60)

    print("\n" + "=" * 60)

    print("RESULT MATRIX")

    print("=" * 60)

    for name, answer in results.items():

        print(f"{name}: {answer}")

    print("=" * 60)


if __name__ == "__main__":

    run_diagnostics()