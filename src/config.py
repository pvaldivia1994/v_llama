from __future__ import annotations

import json
from dataclasses import dataclass, fields as dc_fields
from pathlib import Path
from typing import Optional

from .exceptions import ConfigError


@dataclass
class ConfigSchema:
    models_directory: str = "C:/_IA/_llama_models"
    default_model: str = "Qwen3-8B-Q4_K_M.gguf"
    n_ctx: int = 4096
    n_batch: int = 512
    gpu_layers: int = -1
    threads: int = 8
    flash_attn: bool = True
    temperature: float = 0.75
    top_p: float = 0.9
    top_k: int = 40
    repeat_penalty: float = 1.15
    max_tokens: int = 2048
    seed: int = -1
    show_thinking: bool = True


class ConfigManager:
    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            self._config_path = Path(__file__).parent / "config.json"
        else:
            self._config_path = Path(config_path)

    def load(self) -> ConfigSchema:
        if not self._config_path.exists():
            return ConfigSchema()

        try:
            with open(self._config_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except json.JSONDecodeError as e:
            raise ConfigError(f"Error de sintaxis en {self._config_path}: {e}") from e

        default = ConfigSchema()
        values = {}
        for field in dc_fields(default):
            values[field.name] = raw.get(field.name, getattr(default, field.name))

        return ConfigSchema(**values)
