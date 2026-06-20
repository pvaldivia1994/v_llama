from __future__ import annotations

from unittest import mock

from v_llama.config import ConfigSchema
from v_llama.model import ModelManager


def _empty_native_stream():
    yield {"choices": [{"delta": {}}]}
    yield {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 8, "completion_tokens": 0}}


def _chunk_stream():
    yield {"choices": [{"delta": {"content": "Hola"}}]}
    yield {"choices": [{"delta": {"content": " mundo"}}]}
    yield {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 8, "completion_tokens": 2}}


def test_native_stream_falls_back_to_chat_handler_when_empty():
    mm = ModelManager(ConfigSchema())
    fallback_handler = mock.Mock(return_value=_chunk_stream())
    mm._model = mock.Mock(
        create_chat_completion=mock.Mock(return_value=_empty_native_stream()),
        chat_handler=fallback_handler,
        chat_format=None,
    )

    chunks = list(
        mm.generate(
            messages=[{"role": "user", "content": "hola"}],
            stream=True,
            max_tokens=16,
        )
    )

    assert fallback_handler.called
    assert any(
        chunk.get("choices", [{}])[0].get("delta", {}).get("content") == "Hola"
        for chunk in chunks
    )
