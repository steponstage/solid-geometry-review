"""Chunk textbook text and retrieve page-tagged evidence for wrong questions.

This is a deliberately small retrieval helper used as a lightweight RAG step.
It ranks chunks by shared character bigrams (with inverse document frequency)
instead of calling an embedding model, so it works without extra dependencies
or API calls.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

PAGE_MARKER_RE = re.compile(r"\[第\s*(\d+)\s*页\]")
TOKEN_SEGMENT_RE = re.compile(r"[a-z0-9\u4e00-\u9fff]+")


@dataclass(frozen=True)
class TextbookChunk:
    page: int | None
    text: str


def split_pages(text: str) -> list[tuple[int | None, str]]:
    """Split ingested textbook text into ``(page, content)`` pairs."""

    source = text or ""
    markers = list(PAGE_MARKER_RE.finditer(source))
    if not markers:
        content = source.strip()
        return [(None, content)] if content else []

    pages: list[tuple[int | None, str]] = []
    prefix = source[: markers[0].start()].strip()
    if prefix:
        pages.append((None, prefix))
    for index, marker in enumerate(markers):
        start = marker.end()
        end = markers[index + 1].start() if index + 1 < len(markers) else len(source)
        content = source[start:end].strip()
        if content:
            pages.append((int(marker.group(1)), content))
    return pages


def _split_page_content(
    content: str, chunk_chars: int, overlap: int
) -> list[str]:
    cleaned = re.sub(r"\s+", " ", content).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_chars, len(cleaned))
        if end < len(cleaned):
            window_start = start + max(1, chunk_chars // 2)
            candidates = [
                cleaned.rfind(mark, window_start, end)
                for mark in ("。", "；", ";", ".", "!", "?", "！", "？", " ")
            ]
            cut = max(candidates)
            if cut >= window_start:
                end = cut + 1
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


@lru_cache(maxsize=8)
def chunk_textbook(
    text: str, chunk_chars: int = 360, overlap: int = 80
) -> tuple[TextbookChunk, ...]:
    """Split ``text`` into page-tagged chunks for evidence retrieval."""

    chunks: list[TextbookChunk] = []
    for page, content in split_pages(text):
        for piece in _split_page_content(content, chunk_chars, overlap):
            chunks.append(TextbookChunk(page=page, text=piece))
    return tuple(chunks)


def _tokens(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    tokens: set[str] = set()
    for segment in TOKEN_SEGMENT_RE.findall(normalized):
        if len(segment) == 1:
            tokens.add(segment)
        else:
            tokens.update(segment[index : index + 2] for index in range(len(segment) - 1))
    return tokens


def find_evidence(
    query: str,
    chunks: tuple[TextbookChunk, ...] | list[TextbookChunk],
    *,
    limit: int = 2,
) -> list[TextbookChunk]:
    """Return the chunks most lexically similar to ``query``."""

    if not chunks or not str(query).strip():
        return []
    query_tokens = _tokens(query)
    if not query_tokens:
        return []

    tokenized = [(_tokens(chunk.text), chunk) for chunk in chunks]
    document_count = len(tokenized)
    document_frequency: dict[str, int] = {}
    for tokens, _ in tokenized:
        for token in tokens:
            document_frequency[token] = document_frequency.get(token, 0) + 1

    scored: list[tuple[float, int, TextbookChunk]] = []
    for index, (tokens, chunk) in enumerate(tokenized):
        shared = query_tokens & tokens
        if not shared:
            continue
        score = sum(
            math.log((document_count + 1) / (document_frequency[token] + 1)) + 1.0
            for token in shared
        )
        scored.append((score, index, chunk))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [chunk for _, _, chunk in scored[:limit]]
