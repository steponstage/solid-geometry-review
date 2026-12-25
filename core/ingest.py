"""Extract readable text from uploaded textbook / exam files."""

from __future__ import annotations

from pathlib import Path

MAX_PDF_PAGES = 160


class IngestError(ValueError):
    """The uploaded file cannot be converted to usable text."""


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise IngestError("无法识别文本文件编码，请另存为 UTF-8 后再上传。")


def extract_text_from_upload(filename: str, data: bytes) -> tuple[str, int | None]:
    """Return ``(text, page_count)`` for a PDF or plain-text upload.

    PDFs are converted page by page and tagged with ``[第 n 页]`` markers.
    Image-only scans are rejected because this project does not include OCR.
    """

    if not data:
        raise IngestError("上传的文件是空的。")
    suffix = Path(filename or "").suffix.lower()

    if suffix in {".txt", ".md", ".markdown"}:
        text = _decode_text(data).strip()
        if not text:
            raise IngestError("文件里没有可读的文字。")
        return text, None

    if suffix != ".pdf":
        raise IngestError("目前支持 PDF、TXT 和 Markdown 文件。")

    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover - dependency is in requirements
        raise IngestError("当前环境没有安装 PDF 解析依赖 pymupdf。") from exc

    document = pymupdf.open(stream=data, filetype="pdf")
    try:
        page_count = document.page_count
        pages: list[str] = []
        for index in range(min(page_count, MAX_PDF_PAGES)):
            text = document.load_page(index).get_text("text") or ""
            if text.strip():
                pages.append(f"[第 {index + 1} 页]\n{text.strip()}")
    finally:
        document.close()

    combined = "\n\n".join(pages).strip()
    if len(combined) < 20:
        raise IngestError(
            "没有从 PDF 中提取到有效文字，可能是扫描版或图片型 PDF；"
            "当前版本暂不支持 OCR，请改用文字版 PDF 或直接粘贴文本。"
        )
    return combined, page_count


def truncate_text(text: str, max_chars: int = 8000) -> tuple[str, bool]:
    """Trim text for an LLM prompt and report whether anything was cut."""

    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned, False
    return cleaned[:max_chars], True
