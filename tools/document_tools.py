from pathlib import Path

import pymupdf

from core.state import Evidence


def read_pdf(file_path: Path) -> list[Evidence]:
    evidence = []

    with pymupdf.open(file_path) as document:
        for page_number, page in enumerate(document, start=1):

            content = page.get_text().strip()

            if content:
                evidence.append({
                    "source": file_path.name,
                    "page": page_number,
                    "content": content,
                })

    return evidence


def read_txt(file_path: Path) -> list[Evidence]:

    content = file_path.read_text(
        encoding="utf-8-sig"
    ).strip()

    if not content:
        return []

    return [{
        "source": file_path.name,
        "page": None,
        "content": content,
    }]


def load_documents(
    directory: str = "data"
) -> list[Evidence]:

    data_path = Path(directory)

    if not data_path.is_dir():
        raise FileNotFoundError(directory)

    evidence = []

    for file_path in sorted(data_path.iterdir()):

        if not file_path.is_file():
            continue

        suffix = file_path.suffix.lower()

        if suffix == ".pdf":
            evidence.extend(read_pdf(file_path))

        elif suffix == ".txt":
            evidence.extend(read_txt(file_path))

    return evidence

import re


def tokenize(text: str) -> set[str]:

    text = text.casefold()

    text = text.replace("ي", "ی")
    text = text.replace("ك", "ک")

    return set(re.findall(r"\w+", text))


def search_evidence(
    query: str,
    evidence: list[Evidence],
    top_k: int = 5,
) -> list[Evidence]:

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    scored_evidence = []

    for item in evidence:

        content_tokens = tokenize(item["content"])

        score = len(
            query_tokens.intersection(content_tokens)
        )

        if score > 0:
            scored_evidence.append((score, item))

    scored_evidence.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    return [
        item
        for score, item in scored_evidence[:top_k]
    ]