from __future__ import annotations

from pathlib import Path
from typing import Any, Generator, Optional, Union

from .config import ConfigManager, ConfigSchema
from .exceptions import (
    ConfigError,
    EmptyPromptError,
    InferenceError,
    InvalidModelError,
    ModelNotFoundError,
    ModelNotLoadedError,
    OOMError,
    VLLaMAError,
)
from .memory import ChatResponse
from .model import ModelManager
from .session import Session

__version__ = "0.2.0"


class VLLaMA:
    def __init__(
        self,
        config_path: Optional[str] = None,
        model: Optional[str] = None,
        auto_load: bool = True,
    ):
        self._config_mgr = ConfigManager(config_path)
        self._config: ConfigSchema = self._config_mgr.load()

        self._model = ModelManager(self._config)
        self._session = Session(None, self._config)

        if auto_load:
            try:
                self._model.load_model(model)
                self._session.bind_model(self._model)
            except Exception as e:
                print(f"[WARN] No se pudo cargar el modelo: {e}")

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
        return self._session.chat(
            system=system, user=user, history=history,
            stream=stream, return_thinking=return_thinking,
            max_tokens=max_tokens, temperature=temperature,
            top_p=top_p, top_k=top_k, repeat_penalty=repeat_penalty,
        )

    def load_model(self, model_path: Optional[str] = None) -> None:
        self._model.load_model(model_path)
        self._session.bind_model(self._model)

    def unload_model(self) -> None:
        self._model.unload_model()

    @property
    def model_name(self) -> str:
        return self._model.model_name

    @property
    def model_loaded(self) -> bool:
        return self._model.is_loaded

    def get_model_info(self) -> dict:
        return self._model.get_model_info()

    def list_models(self) -> list[str]:
        return self._model.list_models()

    def count_tokens(self, text: str) -> int:
        return self._session.count_tokens(text)


__all__ = [
    "VLLaMA",
    "ChatResponse",
    "ConfigSchema",
    "VLLaMAError",
    "ModelNotFoundError",
    "InvalidModelError",
    "OOMError",
    "EmptyPromptError",
    "ConfigError",
    "InferenceError",
    "ModelNotLoadedError",
    "__version__",
]
