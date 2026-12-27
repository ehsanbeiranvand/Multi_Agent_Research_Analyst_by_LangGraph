from pydantic import BaseModel, Field

from core.llm_client import get_llm


# ==================================================
# Structured Output Schema
# ==================================================

class QuestionRequirements(BaseModel):

    requirements: list[str] = Field(
        min_length=1,
        max_length=5,
        description=(
            "Independent questions covering "
            "all explicit information requests"
        ),
    )


# ==================================================
# Automatic Question Decomposition
# ==================================================

def decompose_question(question):

    prompt = f"""
Split the question into independent
atomic questions.

Rules:

- Keep the original topic.
- Preserve every explicit information request.
- Do not add new requirements.
- Do not narrow the original meaning.
- Do not answer the question.
- Keep a simple question unchanged.
- Preserve the original language.
- Preserve explicit quantities and conditions.

For general open-ended categories,
use an atomic question asking for one
representative item.

Do not reduce an explicitly requested
number of items to one item.

Example:

Question:
What are the benefits and limitations
of local LLMs?

Requirements:
- What is a benefit of local LLMs?
- What is a limitation of local LLMs?

Example:

Question:
What are the causes and effects
of inflation?

Requirements:
- What is a cause of inflation?
- What is an effect of inflation?

Example:

Question:
List three benefits of solar energy.

Requirements:
- List three benefits of solar energy.

Example:

Question:
How does solar energy work?

Requirements:
- How does solar energy work?

Question:
{question}
"""

    llm = get_llm().with_structured_output(
        QuestionRequirements,
        method="json_schema",
    )

    result = llm.invoke(prompt)

    if not isinstance(result, QuestionRequirements):

        raise ValueError(
            "Invalid question decomposition."
        )

    return result.requirements


# ==================================================
# Diagnostic Cases
# ==================================================

CASES = [

    (
        "Persian Compound Question",
        "مزایا و محدودیت‌های مدل‌های زبانی محلی چیست؟",
        2,
    ),

    (
        "Persian Simple Question",
        "مدل‌های زبانی محلی چگونه حریم خصوصی را حفظ می‌کنند؟",
        1,
    ),

    (
        "Different Research Domain",
        "دلایل و پیامدهای تورم چیست؟",
        2,
    ),

    (
        "Three Independent Requirements",
        "شرایط نصب، هزینه و نگهداری پنل خورشیدی چیست؟",
        3,
    ),

    (
        "English Compound Question",
        "What are the benefits and limitations of local LLMs?",
        2,
    ),

]


# ==================================================
# Run Diagnostics
# ==================================================

def run_diagnostics():

    passed = 0

    print("\n" + "=" * 60)

    print("AUTOMATIC QUESTION DECOMPOSITION")

    print("=" * 60)

    for name, question, expected_count in CASES:

        print(f"\nTest: {name}")

        print(f"\nQuestion: {question}")

        requirements = decompose_question(
            question
        )

        print("\nExtracted Requirements:")

        for index, requirement in enumerate(
            requirements,
            start=1,
        ):

            print(f"{index}. {requirement}")

        actual_count = len(requirements)

        unique_requirements = {
            item.strip().casefold()
            for item in requirements
        }

        success = (
            actual_count == expected_count
            and all(
                item.strip()
                for item in requirements
            )
            and len(unique_requirements)
            == actual_count
        )

        if success:

            passed += 1

        print(
            f"\nExpected Count: {expected_count}"
        )

        print(
            f"Actual Count: {actual_count}"
        )

        print(
            "Result:",
            "PASS" if success else "FAIL",
        )

        print("-" * 60)

    print("\n" + "=" * 60)

    print(
        f"TOTAL: {passed}/{len(CASES)} PASSED"
    )

    print("=" * 60)


# ==================================================
# Entry Point
# ==================================================

if __name__ == "__main__":

    run_diagnostics()