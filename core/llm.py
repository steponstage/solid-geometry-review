"""Tiny structured-output wrapper around an OpenAI-compatible chat API."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)

ModelT = TypeVar("ModelT", bound=BaseModel)


class LLMError(RuntimeError):
    """A user-facing error while calling or validating the model output."""


def _api_key() -> str:
    return os.getenv("LLM_API_KEY", "").strip()


def api_key_available() -> bool:
    return bool(_api_key())


def _client():
    from openai import OpenAI

    return OpenAI(
        api_key=_api_key(),
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        timeout=60.0,
    )


def _friendly_api_error() -> str:
    return "AI 调用失败。请检查 LLM_API_KEY、网络连接、模型名称和账户额度。"


def call_text(
    system: str,
    user: str,
    *,
    max_tokens: int = 1800,
    temperature: float = 0.2,
) -> str:
    """Call the chat model and return its raw text content."""

    if not _api_key():
        raise LLMError("还没有配置 LLM_API_KEY。请先在本地 .env 或 Streamlit Cloud 的 Secrets 中配置。")

    try:
        client = _client()
        response = client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "deepseek-chat"),
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = response.choices[0].message.content or ""
    except Exception as exc:
        raise LLMError(_friendly_api_error()) from exc

    content = content.strip()
    if not content:
        raise LLMError("AI 返回了空内容，请重试。")
    return content


def _extract_json(text: str) -> object:
    cleaned = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise LLMError("AI 返回的内容不是有效 JSON，请重试。")
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError("AI 返回的 JSON 解析失败，请重试。") from exc


def call_json(
    system: str,
    user: str,
    model: type[ModelT],
    *,
    max_tokens: int = 3000,
    temperature: float = 0.2,
) -> ModelT:
    """Call the model, ask for JSON, and validate it against a Pydantic model."""

    if not _api_key():
        raise LLMError("还没有配置 LLM_API_KEY。请先在本地 .env 或 Streamlit Cloud 的 Secrets 中配置。")

    create_kwargs = {
        "model": os.getenv("LLM_MODEL", "deepseek-chat"),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    try:
        client = _client()
        try:
            response = client.chat.completions.create(
                **create_kwargs,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            message = str(exc).lower()
            if "response_format" not in message and "json_object" not in message:
                raise
            response = client.chat.completions.create(**create_kwargs)
        content = response.choices[0].message.content or ""
    except Exception as exc:
        raise LLMError(_friendly_api_error()) from exc

    payload = _extract_json(content)
    try:
        return model.model_validate(payload)
    except ValidationError as exc:
        raise LLMError("AI 返回的数据结构不完整或格式不正确，请重试或换一段更清晰的文本。") from exc
