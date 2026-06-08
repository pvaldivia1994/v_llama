# v_llama

Minimal chat interface for GGUF LLMs via `llama-cpp-python`. Loads local models, streams responses, returns raw model output (no `<think>` filtering), and exposes inference metrics.

## Requirements

- Python >= 3.11
- [`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python) >= 0.2.0, < 0.4.0
- A GGUF model file

## Install

```bash
pip install llama-cpp-python
```

Clone the repo and import `VLLaMA`:

```python
from v_llama import VLLaMA
```

## Quick start

```python
from v_llama import VLLaMA

llm = VLLaMA()

res = llm.chat(
    system="You are a helpful assistant.",
    user="What is a neural network?",
)

print(res.content)
print(f"{res.duration_ms}ms | {res.tokens_per_second} tok/s")
```

### Streaming

```python
for chunk in llm.chat(system="...", user="Hi", stream=True):
    print(chunk.content, end="", flush=True)
```

The library always returns raw model output. If the model emits `<think>` tags, they appear in `content` as-is. Handle them on the client side if needed.

### Interactive chat

```bash
python examples/console_chat.py --model "path/to/model.gguf"
```

Commands: `/clear`, `/prompt <text>`, `/save <name>`, `/load <name>`, `/show_prompt`, `/exit`.

### Public API

| Method / Property | Description |
|---|---|
| `VLLaMA(config_path, model, auto_load)` | Constructor. Loads config and optionally the model. |
| `chat(system, user, history, stream, ...)` | Send a message. Returns `ChatResponse` or generator. |
| `load_model(model_path)` | Load or switch model. |
| `unload_model()` | Free model and clear VRAM. |
| `model_name` | Active model name. |
| `model_loaded` | `bool` — whether a model is loaded. |
| `get_model_info()` | Dict with model, hardware, and VRAM info. |
| `list_models()` | List `.gguf` files in the configured directory. |
| `count_tokens(text)` | Count tokens (exact or estimated). |

### `chat()` parameters

| Parameter | Default | Description |
|---|---|---|
| `system` | — | System prompt |
| `user` | — | User message |
| `history` | `[]` | Message history as `[{"role": ..., "content": ...}]` |
| `stream` | `False` | Enable streaming |
| `max_tokens` | config | Max tokens to generate |
| `temperature` | config | Sampling temperature |
| `top_p` | config | Nucleus sampling |
| `top_k` | config | Top-K sampling |
| `repeat_penalty` | config | Repeat penalty |

### `ChatResponse`

```python
@dataclass
class ChatResponse:
    content: str             # Raw generated text (includes <think> if model emits it)
    finish_reason: str       # stop, length, error
    success: bool
    error: str
    prompt_tokens: int
    completion_tokens: int
    duration_ms: float
    tokens_per_second: float
    system_tokens: int
    history_tokens: int
    context_limit: int
    context_remaining: int
    temperature: float
    top_p: float
    top_k: int
    repeat_penalty: float
    max_tokens: int
```

## Configuration

Default config file: `src/config.json`. Pass a custom path with `VLLaMA(config_path="...")`.

| Field | Default | Description |
|---|---|---|
| `models_directory` | `C:/_IA/_llama_models` | Directory with GGUF models |
| `default_model` | `Qwen3-8B-Q4_K_M.gguf` | Default model |
| `n_ctx` | `4096` | Context size |
| `n_batch` | `512` | Batch size |
| `gpu_layers` | `-1` | GPU layers (-1 = all) |
| `flash_attn` | `true` | Flash Attention |
| `threads` | `8` | CPU threads |
| `temperature` | `0.75` | Sampling temperature |
| `top_p` | `1.0` | Nucleus sampling (1.0 = disabled) |
| `top_k` | `50` | Top-K sampling |
| `repeat_penalty` | `1.15` | Repeat penalty |
| `max_tokens` | `2048` | Max tokens per response |
| `seed` | `-1` | Random seed (-1 = random) |

## Known issues

### Gemma 3 streaming with llama-cpp-python 0.3.23

`create_chat_completion(stream=True)` returns an empty response for Gemma 3 models. The library detects this and falls back to a non-streaming call, splitting the output into word-level chunks to simulate streaming. No action required.

### Raw `<think>` output

The library does **not** strip `<think>` tags or parse `reasoning_content`. The model's raw text is returned as-is. Use `str.replace()` or regex on the client if you want to hide thinking blocks.

## Project structure

```
v_llama/
├── src/
│   ├── __init__.py      # VLLaMA — main class
│   ├── config.py        # ConfigManager + ConfigSchema
│   ├── model.py         # ModelManager — load/inference
│   ├── session.py       # Session — sync/stream chat
│   ├── memory.py        # ChatResponse dataclass
│   ├── exceptions.py    # Error hierarchy
│   └── utils.py         # TokenCounter + utilities
├── examples/
│   ├── console_chat.py
│   ├── dual_chat.py
│   ├── dual_chat_multimodel.py
│   └── unload_reload.py
├── config.json
├── pyproject.toml
└── README.md
```

## License

MIT
