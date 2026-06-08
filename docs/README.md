# v_llama

Minimal chat interface for GGUF LLMs via `llama-cpp-python`.

## Quick start

```python
from src import VLLaMA

llm = VLLaMA()
res = llm.chat(system="Eres un asistente.", user="Hola")
print(res.content)
```

## API

### `VLLaMA(config_path=None, model=None, auto_load=True)`

| Param | Default | Description |
|-------|---------|-------------|
| `config_path` | `None` | Ruta a un `config.json` personalizado |
| `model` | `None` | Nombre del `.gguf` a cargar (busca en `models_directory`) |
| `auto_load` | `True` | Carga el modelo al instanciar |

```python
# Carga el modelo por defecto del config
llm = VLLaMA(auto_load=True)

# Especifica un modelo distinto
llm = VLLaMA(model="Mistral-7B.gguf")

# Sin carga automática
llm = VLLaMA(auto_load=False)
llm.load_model("Llama-3.1-8B.gguf")
```

### `chat(system, user, history=None, stream=False, **gen_kwargs)`

| Param | Type | Description |
|-------|------|-------------|
| `system` | `str` | System prompt |
| `user` | `str` | Mensaje del usuario |
| `history` | `list[dict]` | Opcional: `[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]` |
| `stream` | `bool` | Si `True`, devuelve un generator |

`**gen_kwargs`: `max_tokens`, `temperature`, `top_p`, `top_k`, `repeat_penalty`, `return_thinking`.

**Sync** — devuelve `ChatResponse`:

```python
res = llm.chat(system="Eres un asistente.", user="Hola")
print(res.content)
```

**Stream** — devuelve `Generator[ChatResponse]`:

```python
for chunk in llm.chat(system="Eres un asistente.", user="Hola", stream=True):
    print(chunk.content, end="")
```

**Con historial** (el cliente lo gestiona):

```python
history = []
res = llm.chat(system="Eres un asistente.", user="Hola")
history.append({"role": "user", "content": "Hola"})
history.append({"role": "assistant", "content": res.content})

res = llm.chat(system="Eres un asistente.", user="Dime un cuento", history=history)
```

### `ChatResponse`

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `content` | `str` | Texto generado |
| `thinking` | `str` | Razonamiento interno (si el modelo lo soporta) |
| `finish_reason` | `str` | `"stop"`, `"length"` o `"error"` |
| `success` | `bool` | `False` si hubo error |
| `error` | `str` | Mensaje de error |
| `prompt_tokens` | `int` | Tokens de entrada |
| `completion_tokens` | `int` | Tokens generados |
| `duration_ms` | `float` | Tiempo de respuesta |
| `tokens_per_second` | `float` | Velocidad |
| `system_tokens` | `int` | Tokens del system prompt |
| `history_tokens` | `int` | Tokens del historial |
| `context_limit` | `int` | `n_ctx` del modelo |
| `context_remaining` | `int` | Contexto libre |
| `temperature` | `float` | Valor usado en la llamada |
| `top_p` | `float` | — |
| `top_k` | `int` | — |
| `repeat_penalty` | `float` | — |
| `max_tokens` | `int` | — |

### `load_model(model_path=None)`

Carga (o cambia) el modelo. Sin argumento usa el `default_model` del config.

```python
llm.load_model("Qwen3-8B-Q4_K_M.gguf")
llm.load_model("C:/modelos/mi-modelo.gguf")
```

### `list_models()`

Lista los `.gguf` disponibles en `models_directory`.

```python
for m in llm.list_models():
    print(m)
```

### `count_tokens(text)`

Cuenta tokens exactos (usa el tokenizer del modelo cargado).

```python
llm.count_tokens("Hola mundo")
```

### `get_model_info()`

Devuelve un dict con metadatos del modelo cargado.

```python
llm.get_model_info()
# { "n_ctx": 4096, "n_gpu_layers": -1, ... }
```

### Propiedades

| Propiedad | Descripción |
|-----------|-------------|
| `model_name` | Nombre del modelo cargado |
| `model_loaded` | `bool` |

## Configuración

`ConfigSchema` (campos con sus defaults):

| Campo | Default | Descripción |
|-------|---------|-------------|
| `models_directory` | `"C:/_IA/_llama_models"` | Carpeta donde buscar .gguf |
| `default_model` | `"Qwen3-8B-Q4_K_M.gguf"` | Modelo por defecto |
| `n_ctx` | `4096` | Contexto máximo |
| `n_batch` | `512` | Tamaño de batch |
| `gpu_layers` | `-1` | Capas en GPU (-1 = todas) |
| `threads` | `8` | Hilos de CPU |
| `flash_attn` | `True` | Flash attention |
| `temperature` | `0.75` | Default de generación |
| `top_p` | `0.9` | — |
| `top_k` | `40` | — |
| `repeat_penalty` | `1.15` | — |
| `max_tokens` | `2048` | Máximo de tokens a generar |
| `seed` | `-1` | Seed (-1 = aleatorio) |
| `show_thinking` | `True` | Mostrar razonamiento por defecto |

Se puede sobreescribir con un `config.json`:

```json
{
  "models_directory": "C:/_IA/_llama_models",
  "temperature": 0.7,
  "n_ctx": 8192
}
```

```python
llm = VLLaMA(config_path="mi-config.json")
```

## Excepciones

| Excepción | Causa |
|-----------|-------|
| `VLLaMAError` | Base de todas |
| `ConfigError` | Error en el config.json |
| `ModelNotFoundError` | Archivo .gguf no encontrado |
| `InvalidModelError` | Archivo no es un GGUF válido |
| `OOMError` | Memoria insuficiente |
| `InferenceError` | Error durante generación |
| `ModelNotLoadedError` | Se intentó generar sin modelo cargado |

## Ejemplos

| Archivo | Descripción |
|---------|-------------|
| `examples/console_chat.py` | Chat interactivo por consola |
| `examples/dual_chat.py` | Dos personajes generan diálogo automático |
| `examples/dual_chat_multimodel.py` | Dos modelos GGUF conversan entre sí |

## Desarrollo

```bash
git clone ...
cd v_llama
pip install -e .
```

Los ejemplos usan `from src import VLLaMA` (agregan la raíz del repo al path automáticamente).
