from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import VLLaMA


DIM = "\033[90m"
CYAN = "\033[36m"
RESET = "\033[0m"


def _show_stats(r) -> None:
    total = r.prompt_tokens + r.completion_tokens
    remaining = r.context_remaining
    pct = round((total / r.context_limit) * 100, 1) if r.context_limit else 0

    print()
    print(
        f"{DIM}"
        f"[{r.duration_ms}ms | {r.tokens_per_second} tok/s]\n"
        f"  prompt  {r.prompt_tokens:>6}  (system {r.system_tokens}, "
        f"history {r.history_tokens}, user {r.prompt_tokens - r.system_tokens - r.history_tokens})\n"
        f"  output  {r.completion_tokens:>6}\n"
        f"  total   {total:>6}  ({pct}% de {r.context_limit})\n"
        f"  libre   {remaining:>6}\n"
        f"  config: t={r.temperature}, p={r.top_p}, k={r.top_k}, "
        f"rp={r.repeat_penalty}, max={r.max_tokens}"
        f"{RESET}"
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Chat por consola con v_llama")
    parser.add_argument("--config", help="Ruta al config.json")
    parser.add_argument("--model", help="Nombre o ruta del modelo GGUF")
    parser.add_argument("--no-stream", action="store_true", help="Deshabilitar streaming")
    args = parser.parse_args()

    llm = VLLaMA(config_path=args.config, auto_load=False)

    if args.model:
        llm.load_model(args.model)
    else:
        print("Cargando modelo por defecto...")
        llm.load_model()

    print(f"\nModelo: {llm.model_name}")
    print("Comandos: /clear  /prompt <texto>  /exit\n")

    stream = not args.no_stream
    system_prompt = "Eres un asistente útil y natural."
    history: list[dict] = []

    while True:
        try:
            user = input(f"{CYAN}Tu:{RESET} ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user.strip():
            continue

        if user.startswith("/"):
            parts = user.split(maxsplit=1)
            cmd = parts[0].lower()

            if cmd == "/exit":
                break
            elif cmd == "/clear":
                history.clear()
                print("[Historial limpiado]")
                continue
            elif cmd == "/prompt":
                if len(parts) < 2:
                    print("[Uso: /prompt <nuevo system prompt>]")
                    continue
                system_prompt = parts[1]
                history.clear()
                print("[System prompt actualizado, historial limpiado]")
                continue
            else:
                print(f"[Comando desconocido: {cmd}]")
                continue

        print("Asistente: ", end="", flush=True)

        if stream:
            full = ""
            for chunk in llm.chat(system=system_prompt, user=user, history=history, stream=True):
                print(chunk.content, end="", flush=True)
                full += chunk.content
                stats = chunk
            print()
            _show_stats(stats)
            history.append({"role": "user", "content": user})
            history.append({"role": "assistant", "content": full})
        else:
            res = llm.chat(system=system_prompt, user=user, history=history, stream=False)
            print(res.content)
            _show_stats(res)
            history.append({"role": "user", "content": user})
            history.append({"role": "assistant", "content": res.content})


if __name__ == "__main__":
    main()
