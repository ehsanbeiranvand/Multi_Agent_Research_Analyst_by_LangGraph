import pytest
import pymupdf

from tools.document_tools import (
    read_pdf,
    read_txt,
    load_documents,
)


def test_read_txt(tmp_path):

    file_path = tmp_path / "research.txt"

    file_path.write_text(
        "Local LLMs improve data privacy.",
        encoding="utf-8",
    )

    result = read_txt(file_path)

    assert len(result) == 1
    assert result[0]["source"] == "research.txt"
    assert result[0]["page"] is None
    assert result[0]["content"] == (
        "Local LLMs improve data privacy."
    )


def test_read_empty_txt(tmp_path):

    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    assert read_txt(file_path) == []


def test_read_pdf(tmp_path):

    file_path = tmp_path / "research.pdf"

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text(
            (72, 72),
            "AI improves research efficiency."
        )
        document.save(file_path)

    result = read_pdf(file_path)

    assert len(result) == 1
    assert result[0]["source"] == "research.pdf"
    assert result[0]["page"] == 1
    assert "AI improves research efficiency." in (
        result[0]["content"]
    )


def test_load_documents(tmp_path):

    (tmp_path / "first.txt").write_text(
        "First research document.",
        encoding="utf-8",
    )

    (tmp_path / "second.txt").write_text(
        "Second research document.",
        encoding="utf-8",
    )

    (tmp_path / "ignored.csv").write_text(
        "Unsupported format.",
        encoding="utf-8",
    )

    result = load_documents(str(tmp_path))

    assert len(result) == 2


def test_empty_directory(tmp_path):

    assert load_documents(str(tmp_path)) == []


def test_missing_directory(tmp_path):

    with pytest.raises(FileNotFoundError):
        load_documents(str(tmp_path / "missing"))