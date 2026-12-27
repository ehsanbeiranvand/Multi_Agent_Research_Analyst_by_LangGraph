import re

from typing import Callable


# ==================================================
# Fallback Eligibility and Question Decomposition
# ==================================================

def extract_atomic_requirements(
    question: str,
) -> list[str]:

    question = " ".join(question.split())

    # English: Benefits and Limitations

    match = re.fullmatch(
        r"What are the benefits and limitations "
        r"of ([^?]+)\?",
        question,
        flags=re.IGNORECASE,
    )

    if match:

        topic = match.group(1).strip()

        if re.search(
            r"\d|\b(?:and|or|versus|vs|compared|"
            r"compare|between|each|all|three|two)\b",
            topic,
            flags=re.IGNORECASE,
        ):

            return []

        return [

            f"What is a benefit of {topic}?",

            f"What is a limitation of {topic}?",

        ]

    # Persian: Benefits and Limitations

    match = re.fullmatch(
        r"مزایا و محدودیت‌های (.+?) چیست[؟?]",
        question,
    )

    if match:

        topic = match.group(1).strip()

        if re.search(
            r"\d|(?:^|\s)(?:و|یا|در مقایسه|"
            r"هر|همه|دو|سه)(?:\s|$)",
            topic,
        ):

            return []

        return [

            f"یک مزیت {topic} چیست؟",

            f"یک محدودیت {topic} چیست؟",

        ]

    return []


# ==================================================
# Text Normalization
# ==================================================

def normalize_text(text: str) -> str:

    text = re.sub(
        r"\[E\d+\]",
        "",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    text = re.sub(
        r"\s+([.,!?;:،؛؟])",
        r"\1",
        text,
    )

    return text.strip()


# ==================================================
# Report Segmentation
# ==================================================

def segment_report(report: str) -> list[str]:

    segments = []

    for line in report.splitlines():

        line = line.strip()

        if not line:

            continue

        citations = re.findall(
            r"\[E\d+\]",
            line,
        )

        # Conservative fallback:
        # Reject compound or uncited report lines.

        if len(citations) != 1:

            return []

        if not re.search(
            r"\[E\d+\]\s*[.!?؟]?\s*$",
            line,
        ):

            return []

        normalized = normalize_text(line)

        if not normalized:

            return []

        segments.append(normalized)

    return segments


# ==================================================
# Atomic Semantic Evaluation
# ==================================================

def evaluate_atomic_coverage(
    requirements: list[str],
    segments: list[str],
    ask_binary: Callable[[str], str],
    cache: dict,
) -> bool:

    if not requirements or not segments:

        return False

    for requirement in requirements:

        covered = False

        for segment in segments:

            segment = normalize_text(segment)

            if not segment:

                continue

            key = (
                requirement,
                segment,
            )

            if key not in cache:

                prompt = f"""
Text:
{segment}

Question:
{requirement}

Can this question be answered using the text?

Answer only YES or NO.
"""

                cache[key] = ask_binary(prompt)

            if cache[key] == "YES":

                covered = True

                break

        if not covered:

            return False

    return True