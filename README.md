# v_llama

**v_llama** es una interfaz de chat mínima para modelos LLM en formato GGUF usando `llama-cpp-python`. Carga modelos locales, chatea con streaming, extrae pensamientos (`<think>...</think>`) y te da métricas de inferencia.

## Requisitos

- Python >= 3.11
- [`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python) >= 0.2.0, < 0.4.0
- Un modelo GGUF descargado

## Instalación

```bash
pip install llama-cpp-python
```

Clonás el repo y ya podés importar `VLLaMA`:

```python
from v_llama import VLLaMA
```

## Uso básico

```python
from v_llama import VLLaMA

llm = VLLaMA()

res = llm.chat(
    system="Sos un asistente útil.",
    user="¿Qué es una red neuronal?",
)

print(res.content)
print(f"{res.duration_ms}ms | {res.tokens_per_second} tok/s")
```

### Streaming

```python
for chunk in llm.chat(system="...", user="Hola", stream=True):
    print(chunk.content, end="", flush=True)
```

### Extracción de pensamientos

Si el modelo devuelve `reasoning_content` o tags `<think>...</think>` en el contenido, se separa automáticamente:

```python
res = llm.chat(system="...", user="Resolvé paso a paso", return_thinking=True)
print("Pensamiento:", res.thinking)
print("Respuesta:", res.content)
```

### Ejemplo interactivo por consola

```bash
python examples/console_chat.py --model "ruta/al/modelo.gguf"
```

Comandos disponibles: `/clear` (limpia historial), `/prompt <texto>` (cambia system prompt), `/exit`.

### API pública

| Método / Propiedad | Descripción |
|---|---|
| `VLLaMA(config_path, model, auto_load)` | Constructor. Carga configuración y opcionalmente el modelo. |
| `chat(system, user, history, stream, ...)` | Envía un mensaje. Devuelve `ChatResponse` o generator. |
| `load_model(model_path)` | Carga (o cambia) el modelo. |
| `unload_model()` | Libera el modelo y limpia VRAM. |
| `model_name` | Nombre del modelo activo. |
| `model_loaded` | `bool` — si hay un modelo cargado. |
| `get_model_info()` | Dict con info del modelo, hardware y VRAM. |
| `list_models()` | Lista modelos `.gguf` en el directorio configurado. |
| `count_tokens(text)` | Cuenta tokens exactos o estimados. |

### `ChatResponse`

```python
@dataclass
class ChatResponse:
    content: str             # Texto generado
    thinking: str            # Pensamiento extraído
    finish_reason: str       # stop, length, error
    success: bool
    error: str
    prompt_tokens: int
    completion_tokens: int
    duration_ms: float
    tokens_per_second: float
    context_limit: int
    context_remaining: int
    # Parámetros usados: temperature, top_p, top_k, repeat_penalty, max_tokens
```

## Configuración

Por defecto busca `src/config.json`. Podés pasar una ruta custom con `VLLaMa(config_path="...")`.

Campos principales:

| Campo | Default | Descripción |
|---|---|---|
| `models_directory` | `C:/_IA/_llama_models` | Carpeta con modelos GGUF |
| `default_model` | `Qwen3-8B-Q4_K_M.gguf` | Modelo por defecto |
| `n_ctx` | `4096` | Tamaño del contexto |
| `gpu_layers` | `-1` | Capas en GPU (-1 = todas) |
| `flash_attn` | `true` | Flash Attention |
| `temperature` | `0.75` | Temperatura de sampling |
| `show_thinking` | `true` | Mostrar pensamientos por defecto |

## Estructura del proyecto

```
v_llama/
├── src/
│   ├── __init__.py      # VLLaMA — clase principal
│   ├── config.py        # ConfigManager + ConfigSchema
│   ├── model.py         # ModelManager — carga/inferencia
│   ├── session.py       # Session — chat sync/stream
│   ├── memory.py        # ChatResponse dataclass
│   ├── exceptions.py    # Jerarquía de errores
│   └── utils.py         # TokenCounter y utilidades
├── examples/
│   ├── console_chat.py
│   ├── dual_chat.py
│   ├── dual_chat_multimodel.py
│   └── unload_reload.py
├── tests/               # Vacío — placeholder
├── config.json          # Config global del proyecto
├── pyproject.toml
└── README.md
```

## Licencia

MIT
