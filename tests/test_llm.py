from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from core import llm
from core.llm import LLMError, _extract_json, call_json


class Payload(BaseModel):
    value: int


def _fake_response(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def test_extract_json_accepts_fenced_json():
    assert _extract_json('```json\n{"value": 3}\n```') == {"value": 3}


def test_call_json_with_fake_client(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_: _fake_response('{"value": 7}')
            )
        )
    )
    monkeypatch.setattr(llm, "_client", lambda: fake_client)

    result = call_json("system", "user", Payload)
    assert result.value == 7


def test_call_json_rejects_invalid_payload(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_: _fake_response('{"wrong": 7}')
            )
        )
    )
    monkeypatch.setattr(llm, "_client", lambda: fake_client)

    with pytest.raises(LLMError):
        call_json("system", "user", Payload)


def test_call_json_requires_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    with pytest.raises(LLMError):
        call_json("system", "user", Payload)
