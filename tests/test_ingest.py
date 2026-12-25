import pymupdf
import pytest

from core.ingest import IngestError, extract_text_from_upload, truncate_text


def _pdf_with_text(text: str) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


def test_extract_pdf_text_with_page_marker():
    data = _pdf_with_text("Example textbook chapter about planes and spheres.")
    text, pages = extract_text_from_upload("book.pdf", data)
    assert pages == 1
    assert "[第 1 页]" in text
    assert "planes and spheres" in text


def test_extract_plain_text():
    text, pages = extract_text_from_upload("notes.md", "第一章 平面\n".encode("utf-8"))
    assert pages is None
    assert "平面" in text


def test_reject_empty_and_unsupported_files():
    with pytest.raises(IngestError):
        extract_text_from_upload("empty.txt", b"")
    with pytest.raises(IngestError):
        extract_text_from_upload("notes.docx", b"something")


def test_image_only_pdf_is_rejected():
    document = pymupdf.open()
    document.new_page()
    data = document.tobytes()
    document.close()
    with pytest.raises(IngestError):
        extract_text_from_upload("scan.pdf", data)


def test_truncate_text_reports_cut():
    text, was_cut = truncate_text("abcdef", max_chars=3)
    assert text == "abc"
    assert was_cut is True
