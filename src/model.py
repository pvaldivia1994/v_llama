from __future__ import annotations

import gc
import logging
import subprocess
from pathlib import Path
from typing import Any, Optional

import llama_cpp.llama_chat_format as llama_chat_format

from .config import ConfigSchema

log = logging.getLogger("v_llama.model")
from .exceptions import (
    InferenceError,
    InvalidModelError,
    ModelNotFoundError,
    OOMError,
)


class ModelManager:
    def __init__(self, config: ConfigSchema):
        self._config = config
        self._model: Any = None
        self._model_name: str = "No cargado"

    def list_models(self) -> list[str]:
        from pathlib import Path
        d = Path(self._config.models_directory)
        if not d.exists():
            return []
        return sorted([p.name for p in d.iterdir() if p.suffix == ".gguf"])
        self._model_path: str = ""
        self._tokenize_fn: Optional[Any] = None
        self._estimated_vram: float = 0.0
        self._hw_cache: Optional[dict] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def tokenize_fn(self) -> Optional[Any]:
        return self._tokenize_fn

    def _resolve_model_path(self, model_path: Optional[str] = None) -> Path:
        if model_path:
            path = Path(model_path)
            if path.is_absolute():
                return path
            return Path(self._config.models_directory) / path
        return Path(self._config.models_directory) / self._config.default_model

    def load_model(self, model_path: Optional[str] = None) -> None:
        path = self._resolve_model_path(model_path)
        log.info("Cargando modelo: %s", path)

        if not path.exists():
            log.error("Modelo no encontrado: %s", path)
            raise ModelNotFoundError(f"Modelo no encontrado: {path}")
        if not path.is_file():
            log.error("No es un archivo: %s", path)
            raise InvalidModelError(f"No es un archivo: {path}")

        try:
            from llama_cpp import Llama
        except ImportError as e:
            raise ImportError(
                "llama-cpp-python no está instalado. "
                "Ejecuta: pip install llama-cpp-python"
            ) from e

        kwargs: dict[str, Any] = {
            "model_path": str(path),
            "n_ctx": self._config.n_ctx,
            "n_batch": self._config.n_batch,
            "n_threads": self._config.threads,
            "flash_attn": self._config.flash_attn,
            "verbose": False,
        }

        cuda = self._check_cuda()
        kwargs["n_gpu_layers"] = self._config.gpu_layers if cuda else 0

        if self._config.seed != -1:
            kwargs["seed"] = self._config.seed

        try:
            model = Llama(**kwargs)
        except Exception as e:
            err = str(e).lower()
            if any(t in err for t in ["out of memory", "cuda out of", "memory", "vram"]):
                raise OOMError(
                    f"Memoria insuficiente para {path.name}. "
                    f"Reduce n_ctx o gpu_layers."
                ) from e
            if any(t in err for t in ["invalid", "corrupt", "format", "gguf"]):
                raise InvalidModelError(f"{path.name} no es un GGUF válido: {e}") from e
            raise InferenceError(f"Error al cargar modelo: {e}") from e

        self._model = model
        self._model_path = str(path)
        self._model_name = self._extract_model_name(path)
        self._estimated_vram = round(path.stat().st_size / (1024 ** 3) * 1.4, 1)

        if hasattr(model, "tokenize"):
            self._tokenize_fn = model.tokenize
        elif hasattr(model, "tokenizer"):
            self._tokenize_fn = model.tokenizer.encode

    def unload_model(self) -> None:
        if self._model is None:
            return
        self._model = None
        self._tokenize_fn = None
        self._model_name = "No cargado"
        self._model_path = ""
        self._hw_cache = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _check_cuda(self) -> bool:
        try:
            import llama_cpp
            if hasattr(llama_cpp, "llama_supports_gpu_offload"):
                return llama_cpp.llama_supports_gpu_offload()
        except ImportError:
            pass
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    def get_model_info(self) -> dict:
        return {
            "model_name": self._model_name,
            "model_path": self._model_path,
            "context_size": self._config.n_ctx,
            "gpu_layers": self._config.gpu_layers,
            "estimated_vram": f"{self._estimated_vram} GB",
            "loaded": self.is_loaded,
            **self._get_hardware_info(),
        }

    def _get_hardware_info(self) -> dict:
        if self._hw_cache is not None:
            return self._hw_cache
        hw: dict[str, Any] = {
            "cuda_available": False,
            "gpu_name": "No GPU",
            "vram_total_gb": 0.0,
        }
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
            )
            lines = result.stdout.strip().split("\n")
            if lines and lines[0]:
                parts = [p.strip() for p in lines[0].split(",")]
                if len(parts) >= 2:
                    hw["cuda_available"] = True
                    hw["gpu_name"] = parts[0]
                    hw["vram_total_gb"] = round(float(parts[1]) / 1024, 2)
        except Exception:
            pass
        if not hw["cuda_available"]:
            try:
                import torch
                if torch.cuda.is_available():
                    hw["cuda_available"] = True
                    hw["gpu_name"] = torch.cuda.get_device_name(0)
                    try:
                        free, total = torch.cuda.mem_get_info(0)
                        if total:
                            hw["vram_total_gb"] = round(total / (1024 ** 3), 2)
                    except Exception:
                        pass
            except Exception:
                pass
        self._hw_cache = hw
        return hw

    def _extract_model_name(self, path: Path) -> str:
        try:
            if self._model is not None:
                metadata = getattr(self._model, "metadata", None)
                if metadata:
                    for key in ["general.name", "llama.model_name", "model.name"]:
                        if key in metadata:
                            return str(metadata[key])
        except Exception:
            pass
        name = path.stem
        for suffix in ["-Q4_K_M", "-Q4_K_S", "-Q5_K_M", "-Q5_K_S", "-Q6_K", "-Q8_0"]:
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
        return name

    def generate(
        self,
        messages: list[dict],
        stream: bool = False,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repeat_penalty: Optional[float] = None,
    ) -> Any:
        if self._model is None:
            log.error("generate() llamado sin modelo cargado")
            raise ModelNotFoundError("No hay modelo cargado. Llama a load_model() primero.")

        try:
            gen_kwargs = dict(
                max_tokens=max_tokens or self._config.max_tokens,
                temperature=temperature if temperature is not None else self._config.temperature,
                top_p=top_p if top_p is not None else self._config.top_p,
                top_k=top_k if top_k is not None else self._config.top_k,
                repeat_penalty=repeat_penalty if repeat_penalty is not None else self._config.repeat_penalty,
            )

            if hasattr(self._model, "create_chat_completion"):
                if not stream:
                    return self._model.create_chat_completion(
                        messages=messages, stream=False, **gen_kwargs,
                    )
                return self._stream_native_chat_completion(messages, gen_kwargs)

            prompt = "\n\n".join(
                m["content"] for m in messages if m.get("content")
            )

            if stream:
                return self._model.create_completion(
                    prompt=prompt,
                    stream=True,
                    **gen_kwargs,
                )

            raw = self._model.create_completion(prompt=prompt, **gen_kwargs)
            text = raw["choices"][0]["text"]
            return {
                "choices": [{
                    "message": {
                        "content": text.strip(),
                        "role": "assistant",
                    }
                }],
                "usage": raw.get("usage", {}),
            }

        except Exception as e:
            err = str(e)
            log.exception("generate() falló | messages=%d | error=%s", len(messages), e)
            if any(t in err.lower() for t in [
                "out of memory", "cuda out of", "cuda error: out of memory",
            ]):
                raise OOMError(
                    "Memoria insuficiente durante inferencia. "
                    "Reduce n_ctx o usa un modelo más pequeño."
                ) from e
            raise InferenceError(f"Error durante inferencia: {e}") from e

    def _get_stream_fallback_handler(self):
        handler = getattr(self._model, "chat_handler", None)
        if handler is not None:
            return handler

        chat_format = getattr(self._model, "chat_format", None)
        if isinstance(chat_format, str) and chat_format:
            try:
                return llama_chat_format.get_chat_completion_handler(chat_format)
            except Exception:
                log.debug("No se pudo resolver chat handler para %s", chat_format, exc_info=True)

        return None

    def _stream_native_chat_completion(self, messages: list[dict], gen_kwargs: dict):
        stream = self._model.create_chat_completion(
            messages=messages,
            stream=True,
            **gen_kwargs,
        )

        yielded_text = False
        try:
            for chunk in stream:
                if self._extract_stream_text(chunk):
                    yielded_text = True
                yield chunk
        except Exception as native_error:
            if yielded_text:
                raise
            log.warning(
                "native chat stream failed before yielding text; retrying with chat handler | error=%s",
                native_error,
            )
        else:
            if yielded_text:
                return
            log.warning("native chat stream yielded no text; retrying with chat handler")

        fallback_handler = self._get_stream_fallback_handler()
        if fallback_handler is None:
            raise InferenceError("No se pudo resolver un chat handler para streaming.")

        fallback_stream = fallback_handler(
            llama=self._model,
            messages=messages,
            stream=True,
            **gen_kwargs,
        )
        for chunk in fallback_stream:
            yield chunk

    @staticmethod
    def _extract_stream_text(chunk: Any) -> str:
        if not isinstance(chunk, dict):
            return ""

        choices = chunk.get("choices", [])
        if not choices:
            return ""

        choice = choices[0] or {}
        delta = choice.get("delta", {}) or {}
        return delta.get("content") or choice.get("text", "") or ""
