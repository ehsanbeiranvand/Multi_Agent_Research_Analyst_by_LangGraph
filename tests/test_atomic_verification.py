import pytest

from unittest.mock import Mock

from core.atomic_verification import (
    extract_atomic_requirements,
    normalize_text,
    segment_report,
    evaluate_atomic_coverage,
)


# ==================================================
# Question Eligibility Tests
# ==================================================

def test_english_compound_question():

    question = (
        "What are the benefits and limitations "
        "of local LLMs?"
    )

    result = extract_atomic_requirements(question)

    assert result == [
        "What is a benefit of local LLMs?",
        "What is a limitation of local LLMs?",
    ]


def test_persian_compound_question():

    question = (
        "مزایا و محدودیت‌های مدل‌های زبانی محلی چیست؟"
    )

    result = extract_atomic_requirements(question)

    assert result == [
        "یک مزیت مدل‌های زبانی محلی چیست؟",
        "یک محدودیت مدل‌های زبانی محلی چیست؟",
    ]


@pytest.mark.parametrize(
    "question",
    [
        "",
        "How do local LLMs work?",
        "List three benefits of local LLMs.",
        "Compare local and cloud LLMs.",
        "What are the causes and effects of inflation?",
        "What are the benefits and limitations of GPT-4?",
        "What are the benefits and limitations of local and cloud LLMs?",
        "مزایا و محدودیت‌های مدل‌های محلی و ابری چیست؟",
    ],
)
def test_ineligible_questions(question):

    assert extract_atomic_requirements(question) == []


# ==================================================
# Text Normalization Tests
# ==================================================

def test_remove_citation():

    text = "Local LLMs improve privacy [E1]."

    result = normalize_text(text)

    assert result == "Local LLMs improve privacy."


def test_normalize_whitespace():

    text = "  Local   LLMs   require RAM   .  "

    result = normalize_text(text)

    assert result == "Local LLMs require RAM."


def test_persian_normalization():

    text = "مدل‌های محلی حریم خصوصی را حفظ می‌کنند [E1] ."

    result = normalize_text(text)

    assert result == (
        "مدل‌های محلی حریم خصوصی را حفظ می‌کنند."
    )


def test_empty_normalization():

    assert normalize_text("") == ""


# ==================================================
# Report Segmentation Tests
# ==================================================

def test_valid_atomic_report():

    report = (
        "Local LLMs improve privacy [E1].\n\n"
        "Local LLMs require RAM [E2]."
    )

    result = segment_report(report)

    assert result == [
        "Local LLMs improve privacy.",
        "Local LLMs require RAM.",
    ]


def test_compound_report_rejected():

    report = (
        "Local LLMs improve privacy [E1], "
        "and they require RAM [E2]."
    )

    assert segment_report(report) == []


def test_missing_citation_rejected():

    report = (
        "Local LLMs improve privacy [E1].\n"
        "Local LLMs require RAM."
    )

    assert segment_report(report) == []


def test_invalid_citation_position():

    report = (
        "Local LLMs [E1] improve privacy."
    )

    assert segment_report(report) == []


def test_empty_report():

    assert segment_report("") == []


# ==================================================
# Atomic Coverage Fixtures
# ==================================================

@pytest.fixture
def requirements():

    return [
        "What is a benefit of local LLMs?",
        "What is a limitation of local LLMs?",
    ]


@pytest.fixture
def segments():

    return [
        "Local LLMs improve privacy.",
        "Local LLMs require RAM.",
    ]


# ==================================================
# Atomic Coverage Tests
# ==================================================

def test_complete_coverage(requirements, segments):

    evaluator = Mock(
        side_effect=[
            "YES",
            "NO",
            "YES",
        ]
    )

    result = evaluate_atomic_coverage(
        requirements=requirements,
        segments=segments,
        ask_binary=evaluator,
        cache={},
    )

    assert result is True

    assert evaluator.call_count == 3


def test_missing_limitation(requirements):

    evaluator = Mock(
        side_effect=[
            "YES",
            "NO",
        ]
    )

    result = evaluate_atomic_coverage(
        requirements=requirements,
        segments=[
            "Local LLMs improve privacy."
        ],
        ask_binary=evaluator,
        cache={},
    )

    assert result is False

    assert evaluator.call_count == 2


def test_missing_benefit(requirements):

    evaluator = Mock(
        return_value="NO"
    )

    result = evaluate_atomic_coverage(
        requirements=requirements,
        segments=[
            "Local LLMs require RAM."
        ],
        ask_binary=evaluator,
        cache={},
    )

    assert result is False

    assert evaluator.call_count == 1


def test_empty_requirements(segments):

    evaluator = Mock()

    result = evaluate_atomic_coverage(
        requirements=[],
        segments=segments,
        ask_binary=evaluator,
        cache={},
    )

    assert result is False

    evaluator.assert_not_called()


def test_empty_segments(requirements):

    evaluator = Mock()

    result = evaluate_atomic_coverage(
        requirements=requirements,
        segments=[],
        ask_binary=evaluator,
        cache={},
    )

    assert result is False

    evaluator.assert_not_called()


def test_unexpected_evaluator_response(
    requirements,
    segments,
):

    evaluator = Mock(
        return_value="UNKNOWN"
    )

    result = evaluate_atomic_coverage(
        requirements=requirements,
        segments=segments,
        ask_binary=evaluator,
        cache={},
    )

    assert result is False


# ==================================================
# Cache Tests
# ==================================================

def test_cache_reuse(requirements, segments):

    evaluator = Mock(
        side_effect=[
            "YES",
            "NO",
            "YES",
        ]
    )

    cache = {}

    first_result = evaluate_atomic_coverage(
        requirements=requirements,
        segments=segments,
        ask_binary=evaluator,
        cache=cache,
    )

    assert first_result is True

    assert evaluator.call_count == 3

    second_result = evaluate_atomic_coverage(
        requirements=requirements,
        segments=segments,
        ask_binary=evaluator,
        cache=cache,
    )

    assert second_result is True

    assert evaluator.call_count == 3

    assert len(cache) == 3


def test_cache_normalized_text():

    evaluator = Mock(
        return_value="YES"
    )

    cache = {}

    requirements = [
        "What is a benefit of local LLMs?"
    ]

    first_result = evaluate_atomic_coverage(
        requirements=requirements,
        segments=[
            "Local LLMs improve privacy."
        ],
        ask_binary=evaluator,
        cache=cache,
    )

    second_result = evaluate_atomic_coverage(
        requirements=requirements,
        segments=[
            "Local  LLMs improve privacy [E1] ."
        ],
        ask_binary=evaluator,
        cache=cache,
    )

    assert first_result is True

    assert second_result is True

    assert evaluator.call_count == 1

    assert len(cache) == 1