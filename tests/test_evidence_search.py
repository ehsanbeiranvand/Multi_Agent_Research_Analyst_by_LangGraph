import pytest

from tools.document_tools import (
    tokenize,
    search_evidence,
)


@pytest.fixture
def sample_evidence():

    return [
        {
            "source": "local_llm.pdf",
            "page": 1,
            "content": "Local LLM privacy and security",
        },
        {
            "source": "performance.pdf",
            "page": 2,
            "content": "LLM performance and speed",
        },
        {
            "source": "robotics.pdf",
            "page": 3,
            "content": "Robotics and electronics",
        },
    ]


def test_tokenize():

    assert tokenize("AI ai LLM!") == {"ai", "llm"}


def test_evidence_ranking(sample_evidence):

    result = search_evidence(
        "Local LLM privacy",
        sample_evidence,
    )

    assert len(result) == 2
    assert result[0]["source"] == "local_llm.pdf"
    assert result[1]["source"] == "performance.pdf"


def test_top_k(sample_evidence):

    result = search_evidence(
        "Local LLM privacy",
        sample_evidence,
        top_k=1,
    )

    assert len(result) == 1
    assert result[0]["source"] == "local_llm.pdf"


def test_no_match(sample_evidence):

    assert search_evidence(
        "Agriculture",
        sample_evidence,
    ) == []


def test_empty_query(sample_evidence):

    assert search_evidence(
        "",
        sample_evidence,
    ) == []


def test_empty_evidence():

    assert search_evidence("LLM", []) == []


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k(sample_evidence, top_k):

    with pytest.raises(ValueError):
        search_evidence(
            "LLM",
            sample_evidence,
            top_k=top_k,
        )


def test_persian_normalization():

    assert tokenize("كتاب") == tokenize("کتاب")


def test_persian_search():

    evidence = [
        {
            "source": "ai.txt",
            "page": None,
            "content": "هوش مصنوعی در صنعت",
        },
        {
            "source": "robot.txt",
            "page": None,
            "content": "طراحی ربات صنعتی",
        },
    ]

    result = search_evidence(
        "هوش مصنوعي",
        evidence,
    )

    assert len(result) == 1
    assert result[0]["source"] == "ai.txt"