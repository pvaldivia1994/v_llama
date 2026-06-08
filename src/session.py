from __future__ import annotations

import logging
import time
from typing import Any, Generator, Optional, Union

from .config import ConfigSchema
from .memory import ChatResponse
from .model import ModelManager
from .utils import TokenCounter

log = logging.getLogger("v_llama.session")


class Session:
    def __init__(
        self,
        model_manager: Optional[ModelManager],
        config: ConfigSchema,
    ):
        self._model_manager = model_manager
        self._config = config

        self._token_counter = TokenCounter()
        if model_manager is not None and model_manager.tokenize_fn:
            self._token_counter.bind(model_manager.tokenize_fn)

        self._generation_start: Optional[float] = None

    def bind_model(self, mm: ModelManager) -> None:
        self._model_manager = mm
        if mm.tokenize_fn:
            self._token_counter.bind(mm.tokenize_fn)

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    def chat(
        self,
        system: str,
        user: str,
        history: Optional[list[dict]] = None,
        stream: bool = False,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repeat_penalty: Optional[float] = None,
    ) -> Union[ChatResponse, Generator[ChatResponse, None, None]]:
        if not user or not user.strip():
            log.warning("chat() llamado con prompt vacío")
            return ChatResponse(
                content="", success=False,
                error="El prompt no puede estar vacío.",
                finish_reason="error",
            )

        if self._model_manager is None:
            log.error("chat() llamado sin modelo cargado")
            return ChatResponse(
                content="", success=False,
                error="No hay modelo cargado.",
                finish_reason="error",
            )

        messages = [{"role": "system", "content": system}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user})

        history = history or []

        actual_temp = temperature if temperature is not None else self._config.temperature
        actual_top_p = top_p if top_p is not None else self._config.top_p
        actual_top_k = top_k if top_k is not None else self._config.top_k
        actual_repeat = repeat_penalty if repeat_penalty is not None else self._config.repeat_penalty
        actual_max = max_tokens if max_tokens is not None else self._config.max_tokens

        self._generation_start = time.perf_counter()

        kwargs = dict(
            max_tokens=actual_max, temperature=actual_temp,
            top_p=actual_top_p, top_k=actual_top_k,
            repeat_penalty=actual_repeat,
        )

        base = dict(
            system_tokens=self._token_counter.count(system),
            history_tokens=self._token_counter.count_messages(history),
            context_limit=self._config.n_ctx,
            temperature=actual_temp,
            top_p=actual_top_p,
            top_k=actual_top_k,
            repeat_penalty=actual_repeat,
            max_tokens=actual_max,
        )

        if stream:
            return self._chat_stream(messages, base, **kwargs)
        return self._chat_sync(messages, base, **kwargs)

    def _enrich(
        self, cr: ChatResponse, prompt_tokens: int, completion_tokens: int
    ) -> ChatResponse:
        elapsed = time.perf_counter() - self._generation_start
        ms = round(elapsed * 1000, 1)
        tps = round(completion_tokens / elapsed, 2) if elapsed > 0 and completion_tokens > 0 else 0
        total = prompt_tokens + completion_tokens

        cr.prompt_tokens = prompt_tokens
        cr.completion_tokens = completion_tokens
        cr.duration_ms = ms
        cr.tokens_per_second = tps
        cr.context_remaining = max(0, cr.context_limit - total)

        return cr

    def _chat_sync(
        self, messages: list[dict],
        base: dict, **gen_kwargs
    ) -> ChatResponse:
        try:
            result = self._model_manager.generate(
                messages=messages, stream=False, **gen_kwargs,
            )

            choice = result["choices"][0]
            msg = choice["message"]
            finish = choice.get("finish_reason", "") or ""
            content = msg.get("content") or ""

            if not content:
                log.warning("Respuesta vacía del modelo | finish=%r", finish)

            usage = result.get("usage", {})
            pt = usage.get("prompt_tokens", 0) or self._token_counter.count_messages(messages)
            ct = usage.get("completion_tokens", 0) or self._token_counter.count(content)

            cr = ChatResponse(
                content=content,
                finish_reason=finish,
                **base,
            )
            return self._enrich(cr, pt, ct)

        except Exception as e:
            log.exception("_chat_sync falló | messages=%d | error=%s", len(messages), e)
            return ChatResponse(
                content="", success=False, error=str(e),
                finish_reason="error",
            )

    def _chat_stream(
        self, messages: list[dict],
        base: dict, **gen_kwargs
    ) -> Generator[ChatResponse, None, None]:
        try:
            stream = self._model_manager.generate(
                messages=messages, stream=True, **gen_kwargs,
            )

            col_content = ""
            pt = 0
            ct = 0

            for chunk in stream:
                usage = chunk.get("usage", {})
                if usage:
                    pt = usage.get("prompt_tokens", pt)
                    ct = usage.get("completion_tokens", ct)

                choices = chunk.get("choices", [])
                if not choices:
                    continue

                delta = choices[0].get("delta", {})
                text = delta.get("content") or choices[0].get("text", "") or ""
                if not text:
                    continue

                col_content += text
                yield ChatResponse(content=text)

            pt = pt or self._token_counter.count_messages(messages)
            ct = ct or self._token_counter.count(col_content)
            cr = ChatResponse(**base)
            yield self._enrich(cr, pt, ct)

        except Exception as e:
            log.exception("_chat_stream falló | messages=%d | error=%s", len(messages), e)
            yield ChatResponse(
                content="", success=False, error=str(e),
                finish_reason="error",
            )

    def count_tokens(self, text: str) -> int:
        return self._token_counter.count(text)
