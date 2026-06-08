from __future__ import annotations

import re
import time
from typing import Any, Generator, Optional, Union

from .config import ConfigSchema
from .memory import ChatResponse
from .model import ModelManager
from .utils import TokenCounter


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
        return_thinking: Optional[bool] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repeat_penalty: Optional[float] = None,
    ) -> Union[ChatResponse, Generator[ChatResponse, None, None]]:
        if not user or not user.strip():
            return ChatResponse(
                content="", success=False,
                error="El prompt no puede estar vacío.",
                finish_reason="error",
            )

        if return_thinking is None:
            return_thinking = self._config.show_thinking

        if self._model_manager is None:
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
            return self._chat_stream(messages, return_thinking, base, **kwargs)
        return self._chat_sync(messages, return_thinking, base, **kwargs)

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
        self, messages: list[dict], return_thinking: bool,
        base: dict, **gen_kwargs
    ) -> ChatResponse:
        try:
            result = self._model_manager.generate(
                messages=messages, stream=False, **gen_kwargs,
            )

            choice = result["choices"][0]
            msg = choice["message"]
            finish = choice.get("finish_reason", "")
            response_text = msg.get("content") or ""

            thinking = msg.get("reasoning_content") or ""
            content = response_text

            m = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
            if m:
                if m.group(1).strip():
                    thinking = m.group(1).strip()
                content = content.replace(m.group(0), "", 1).strip()

            u = re.search(r"<think>", content)
            if u:
                content = content[:u.start()].strip()

            if not return_thinking:
                thinking = ""

            usage = result.get("usage", {})
            pt = usage.get("prompt_tokens", 0) or self._token_counter.count_messages(messages)
            ct = usage.get("completion_tokens", 0) or self._token_counter.count(content)

            cr = ChatResponse(
                content=content, thinking=thinking,
                finish_reason=finish,
                **base,
            )
            return self._enrich(cr, pt, ct)

        except Exception as e:
            return ChatResponse(
                content="", success=False, error=str(e),
                finish_reason="error",
            )

    def _chat_stream(
        self, messages: list[dict], return_thinking: bool,
        base: dict, **gen_kwargs
    ) -> Generator[ChatResponse, None, None]:
        try:
            stream = self._model_manager.generate(
                messages=messages, stream=True, **gen_kwargs,
            )

            mode = "content"
            buf = ""
            col_thinking = ""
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
                delta_content = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or ""

                if not delta_content:
                    delta_content = choices[0].get("text", "") or ""

                if reasoning:
                    if return_thinking:
                        yield ChatResponse(thinking=reasoning)
                    continue

                if not delta_content:
                    continue

                buf += delta_content

                while True:
                    if mode == "content":
                        idx = buf.find("<think>")
                        if idx == -1:
                            oc = buf.rfind("<")
                            if oc != -1 and "<think>".startswith(buf[oc:]):
                                if buf[:oc]:
                                    col_content += buf[:oc]
                                    yield ChatResponse(content=buf[:oc])
                                buf = buf[oc:]
                            else:
                                col_content += buf
                                yield ChatResponse(content=buf)
                                buf = ""
                            break
                        if buf[:idx]:
                            col_content += buf[:idx]
                            yield ChatResponse(content=buf[:idx])
                        buf = buf[idx + 7:]
                        mode = "thinking"
                    else:
                        idx = buf.find("</think>")
                        if idx == -1:
                            cc = buf.rfind("<")
                            if cc != -1 and "</think>".startswith(buf[cc:]):
                                if buf[:cc]:
                                    col_thinking += buf[:cc]
                                    if return_thinking:
                                        yield ChatResponse(thinking=buf[:cc])
                                buf = buf[cc:]
                            else:
                                col_thinking += buf
                                if return_thinking:
                                    yield ChatResponse(thinking=buf)
                                buf = ""
                            break
                        if buf[:idx]:
                            col_thinking += buf[:idx]
                            if return_thinking:
                                yield ChatResponse(thinking=buf[:idx])
                        buf = buf[idx + 8:]
                        mode = "content"

            if buf:
                if mode == "thinking":
                    col_thinking += buf
                    if return_thinking:
                        yield ChatResponse(thinking=buf)
                else:
                    col_content += buf
                    yield ChatResponse(content=buf)

            pt = pt or self._token_counter.count_messages(messages)
            ct = ct or self._token_counter.count(col_content)
            cr = ChatResponse(**base)
            yield self._enrich(cr, pt, ct)

        except Exception as e:
            yield ChatResponse(
                content="", success=False, error=str(e),
                finish_reason="error",
            )

    def count_tokens(self, text: str) -> int:
        return self._token_counter.count(text)
