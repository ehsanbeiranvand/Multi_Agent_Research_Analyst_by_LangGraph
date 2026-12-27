import re
from typing import Literal

from pydantic import BaseModel, Field

from core.state import Evidence, ResearchState
from core.llm_client import get_llm

from tools.document_tools import load_documents
from core.atomic_verification import (
    extract_atomic_requirements,
    segment_report,
    evaluate_atomic_coverage,
)

# ==================================================
# Layer 1: Citation Validation
# ==================================================


def validate_citations(
    report: str,
    evidence: list[Evidence],
) -> dict:

    citations = set(
        re.findall(r"\[E(\d+)\]", report)
    )

    valid_ids = {
        str(index)
        for index in range(1, len(evidence) + 1)
    }

    invalid_ids = citations - valid_ids

    errors = []

    if not citations:

        errors.append(
            "Report contains no evidence citations."
        )

    for citation in sorted(invalid_ids, key=int):

        errors.append(
            f"Invalid citation: [E{citation}]"
        )

    return {
        "is_valid": not errors,
        "citations": sorted(citations, key=int),
        "invalid_citations": sorted(
            invalid_ids,
            key=int,
        ),
        "errors": errors,
    }


# ==================================================
# Layer 2: Source Verification
# ==================================================


def verify_sources(
    evidence: list[Evidence],
    directory: str = "data",
) -> dict:

    original_documents = load_documents(directory)

    original_index = {
        (
            item["source"],
            item["page"],
            item["content"],
        )
        for item in original_documents
    }

    verified_ids = []
    invalid_ids = []
    errors = []

    if not evidence:

        errors.append("No evidence to verify.")

    for index, item in enumerate(evidence, start=1):

        evidence_id = f"E{index}"

        evidence_key = (
            item["source"],
            item["page"],
            item["content"],
        )

        if evidence_key in original_index:

            verified_ids.append(evidence_id)

        else:

            invalid_ids.append(evidence_id)

            errors.append(
                f"[{evidence_id}] Evidence does not "
                f"match original source: "
                f"{item['source']}, "
                f"page: {item['page']}"
            )

    return {
        "is_valid": not errors,
        "verified_ids": verified_ids,
        "invalid_ids": invalid_ids,
        "errors": errors,
    }


# ==================================================
# Structured Output Schemas
# ==================================================


class BinaryAnswer(BaseModel):

    answer: Literal["YES", "NO"]


class ReviewResult(BaseModel):

    status: Literal[
        "approved",
        "revision_required",
        "insufficient_evidence",
    ]

    unsupported_claims: list[str] = Field(
        description="Identified unsupported factual claims"
    )

    missing_information: list[str] = Field(
        description="Identified essential missing information"
    )

    feedback: str = Field(
        description="Specific actionable review feedback"
    )


# ==================================================
# Semantic Input Preparation
# ==================================================


def prepare_evidence(
    evidence: list[Evidence],
) -> str:

    return "\n\n".join(
        item["content"]
        for item in evidence
    )


def prepare_report(report: str) -> str:

    cleaned_report = re.sub(
        r"\[E\d+\]",
        "",
        report,
    )

    return " ".join(cleaned_report.split())

#================================================




# ==================================================
# Deterministic Claim Verification
# ==================================================


def normalize_exact_text(text: str) -> str:

    normalized = " ".join(text.split())

    # Ignore a single terminal period.
    if normalized.endswith("."):
        normalized = normalized[:-1].rstrip()

    return normalized


def verify_exact_grounding(
    report: str,
    evidence: list[Evidence],
) -> bool:

    # ----------------------------------------------
    # Step 1: Validate Citations
    # ----------------------------------------------

    citation_result = validate_citations(
        report,
        evidence,
    )

    if not citation_result["is_valid"]:
        return False

    # ----------------------------------------------
    # Step 2: Extract a Single Terminal Citation
    # ----------------------------------------------

    match = re.fullmatch(
        r"\s*(.*?)\s*\[E([1-9]\d*)\]\s*\.?\s*",
        report,
        flags=re.DOTALL,
    )

    if match is None:
        return False

    report_content = match.group(1)

    evidence_id = int(match.group(2))

    if not 1 <= evidence_id <= len(evidence):
        return False

    # Reject additional citations in the report body.

    if re.search(r"\[E\d+\]", report_content):
        return False

    # ----------------------------------------------
    # Step 3: Retrieve the Cited Evidence
    # ----------------------------------------------

    cited_evidence = evidence[evidence_id - 1]

    evidence_content = cited_evidence["content"]

    # ----------------------------------------------
    # Step 4: Normalize Both Texts
    # ----------------------------------------------

    normalized_report = normalize_exact_text(
        report_content
    )

    normalized_evidence = normalize_exact_text(
        evidence_content
    )

    # ----------------------------------------------
    # Step 5: Exact Comparison
    # ----------------------------------------------

    if not normalized_report:
        return False

    return normalized_report == normalized_evidence
# ==================================================
# Binary LLM Engine
# ==================================================


def ask_binary(prompt: str) -> str:

    llm = get_llm().with_structured_output(
        BinaryAnswer,
        method="json_schema",
    )

    result = llm.invoke(prompt)

    if not isinstance(result, BinaryAnswer):

        raise ValueError(
            "Invalid binary evaluation."
        )

    return result.answer


# ==================================================
# Atomic Task 1: Evidence Sufficiency
# ==================================================


def check_evidence(
    question: str,
    evidence: str,
) -> str:

    prompt = f"""
Evidence:
{evidence}

Question:
{question}

Does the evidence answer the question?

Answer only YES or NO.
"""

    return ask_binary(prompt)


# ==================================================
# Atomic Task 2: Claim Verification
# ==================================================


def check_claims(
    evidence: str,
    report: str,
) -> str:

    prompt = f"""
Evidence:
{evidence}

Report:
{report}

Is every factual claim in the report
supported by the evidence?

Answer only YES or NO.
"""

    return ask_binary(prompt)


# ==================================================
# Atomic Task 3: Question Coverage
# ==================================================


def check_question(
    question: str,
    report: str,
) -> str:

    prompt = f"""
Question:
{question}

Report:
{report}

Does the report answer the question?

Answer only YES or NO.
"""

    return ask_binary(prompt)


# ==================================================
# Deterministic Decision Engine
# ==================================================


def determine_review_status(
    evidence_sufficient: bool,
    claims_supported: bool,
    question_answered: bool,
) -> ReviewResult:

    if not evidence_sufficient:

        return ReviewResult(
            status="insufficient_evidence",
            unsupported_claims=[],
            missing_information=[],
            feedback=(
                "Find additional evidence that directly "
                "answers the original research question."
            ),
        )

    if not claims_supported or not question_answered:

        feedback_parts = []

        if not claims_supported:

            feedback_parts.append(
                "Review all factual claims and remove "
                "or correct claims not supported "
                "by the available evidence."
            )

        if not question_answered:

            feedback_parts.append(
                "Answer the original research question "
                "using the available evidence."
            )

        return ReviewResult(
            status="revision_required",
            unsupported_claims=[],
            missing_information=[],
            feedback="\n".join(feedback_parts),
        )

    return ReviewResult(
        status="approved",
        unsupported_claims=[],
        missing_information=[],
        feedback=(
            "The report answers the research question "
            "and its factual claims are supported "
            "by the available evidence."
        ),
    )


# ==================================================
# Layer 3: Atomic Semantic Verification
# ==================================================


# ==================================================
# Layer 3: Hybrid Semantic Verification
# ==================================================


def review_report(
    question: str,
    evidence: list[Evidence],
    report: str,
) -> ReviewResult:

    # ==============================================
    # Prepare Evaluation Context
    # ==============================================

    evidence_text = prepare_evidence(evidence)

    report_text = prepare_report(report)

    # ==============================================
    # Global Evidence Sufficiency
    # ==============================================

    evidence_answer = check_evidence(
        question,
        evidence_text,
    )

    # ==============================================
    # Hybrid Claim Verification
    # ==============================================

    exact_match = verify_exact_grounding(
        report,
        evidence,
    )

    if exact_match:

        claims_answer = "YES"

        verification_method = (
            "DETERMINISTIC_EXACT_MATCH"
        )

    else:

        claims_answer = check_claims(
            evidence_text,
            report_text,
        )

        verification_method = (
            "LLM_SEMANTIC_VERIFICATION"
        )

    # ==============================================
    # Global Question Coverage
    # ==============================================

    question_answer = check_question(
        question,
        report_text,
    )

    # ==============================================
    # Initial Evaluation Results
    # ==============================================

    print("\nGlobal Semantic Evaluation:")

    print(
        "Evidence Sufficiency:",
        evidence_answer,
    )

    print(
        "Verification Method:",
        verification_method,
    )

    print(
        "Claim Verification:",
        claims_answer,
    )

    print(
        "Question Coverage:",
        question_answer,
    )

    # ==============================================
    # Adaptive Fallback Configuration
    # ==============================================

    fallback_used = False

    atomic_cache = {}

    requirements = []

    # ==============================================
    # Fallback Eligibility
    # ==============================================

    if (
        claims_answer == "YES"
        and (
            evidence_answer == "NO"
            or question_answer == "NO"
        )
    ):

        requirements = extract_atomic_requirements(
            question
        )

    # ==============================================
    # Adaptive Atomic Verification
    # ==============================================

    if requirements:

        print("\nAdaptive Fallback Activated")

        print("\nAtomic Requirements:")

        for index, requirement in enumerate(
            requirements,
            start=1,
        ):

            print(f"{index}. {requirement}")

        # ------------------------------------------
        # Atomic Evidence Sufficiency
        # ------------------------------------------

        if evidence_answer == "NO":

            fallback_used = True

            evidence_segments = [

                item["content"]

                for item in evidence

                if item["content"].strip()

            ]

            atomic_evidence_valid = (
                evaluate_atomic_coverage(
                    requirements=requirements,
                    segments=evidence_segments,
                    ask_binary=ask_binary,
                    cache=atomic_cache,
                )
            )

            if atomic_evidence_valid:

                evidence_answer = "YES"

            print(
                "\nAtomic Evidence Sufficiency:",
                "YES" if atomic_evidence_valid else "NO",
            )

        # ------------------------------------------
        # Atomic Report Coverage
        # ------------------------------------------

        if (
            question_answer == "NO"
            and evidence_answer == "YES"
        ):

            report_segments = segment_report(
                report
            )

            if report_segments:

                fallback_used = True

                atomic_report_valid = (
                    evaluate_atomic_coverage(
                        requirements=requirements,
                        segments=report_segments,
                        ask_binary=ask_binary,
                        cache=atomic_cache,
                    )
                )

                if atomic_report_valid:

                    question_answer = "YES"

                print(
                    "\nAtomic Report Coverage:",
                    "YES" if atomic_report_valid else "NO",
                )

            else:

                print(
                    "\nAtomic Report Coverage Skipped:"
                    " Invalid report structure."
                )

    # ==============================================
    # Final Evaluation Results
    # ==============================================

    print("\nFinal Hybrid Evaluation:")

    print(
        "Evidence Sufficiency:",
        evidence_answer,
    )

    print(
        "Claim Verification:",
        claims_answer,
    )

    print(
        "Question Coverage:",
        question_answer,
    )

    print(
        "Adaptive Fallback Used:",
        fallback_used,
    )

    print(
        "Unique Atomic LLM Calls:",
        len(atomic_cache),
    )

    # ==============================================
    # Final Review Decision
    # ==============================================

    return determine_review_status(

        evidence_sufficient=(
            evidence_answer == "YES"
        ),

        claims_supported=(
            claims_answer == "YES"
        ),

        question_answered=(
            question_answer == "YES"
        ),

    )


# ==================================================
# Main Reviewer Agent
# ==================================================


def reviewer_agent(
    state: ResearchState,
) -> dict:

    try:

        evidence = state["evidence"]

        report = state["draft_report"]

        # ------------------------------------------
        # Input Validation
        # ------------------------------------------

        if not evidence:

            return {
                "review_status": "insufficient_evidence",
                "review_feedback": (
                    "No research evidence is available."
                ),
                "error": None,
            }

        if not report.strip():

            return {
                "review_status": "revision_required",
                "review_feedback": (
                    "Generate a non-empty research report."
                ),
                "error": None,
            }

        # ------------------------------------------
        # Source Verification
        # ------------------------------------------

        source_result = verify_sources(evidence)

        if not source_result["is_valid"]:

            invalid_ids = set(
                source_result["invalid_ids"]
            )

            verified_evidence = [
                item
                for index, item in enumerate(
                    evidence,
                    start=1,
                )
                if f"E{index}" not in invalid_ids
            ]

            return {
                "evidence": verified_evidence,
                "draft_report": "",
                "review_status": "insufficient_evidence",
                "review_feedback": "\n".join(
                    source_result["errors"]
                ),
                "error": None,
            }

        # ------------------------------------------
        # Citation Validation
        # ------------------------------------------

        citation_result = validate_citations(
            report,
            evidence,
        )

        if not citation_result["is_valid"]:

            return {
                "review_status": "revision_required",
                "review_feedback": "\n".join(
                    citation_result["errors"]
                ),
                "error": None,
            }

        # ------------------------------------------
        # Semantic Verification
        # ------------------------------------------

        review = review_report(
            question=state["question"],
            evidence=evidence,
            report=report,
        )

        # ------------------------------------------
        # Feedback Aggregation
        # ------------------------------------------

        feedback_parts = [
            review.feedback
        ]

        if review.unsupported_claims:

            feedback_parts.append(
                "Unsupported claims:\n"
                + "\n".join(
                    review.unsupported_claims
                )
            )

        if review.missing_information:

            feedback_parts.append(
                "Missing information:\n"
                + "\n".join(
                    review.missing_information
                )
            )

        # ------------------------------------------
        # Final State Update
        # ------------------------------------------

        return {
            "review_status": review.status,

            "review_feedback": "\n\n".join(
                feedback_parts
            ),

            "error": None,
        }

    except Exception as exc:

        return {
            "review_status": "pending",

            "error": f"Reviewer Agent: {exc}",
        }