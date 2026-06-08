from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ChatResponse:
    content: str = ""
    thinking: str = ""
    finish_reason: str = ""
    success: bool = True
    error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_ms: float = 0
    tokens_per_second: float = 0
    system_tokens: int = 0
    history_tokens: int = 0
    context_limit: int = 0
    context_remaining: int = 0
    temperature: float = 0
    top_p: float = 0
    top_k: int = 0
    repeat_penalty: float = 0
    max_tokens: int = 0
