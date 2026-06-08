from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import VLLaMA


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Dos modelos GGUF conversan entre sí sobre un tópico"
    )
    parser.add_argument("--config", help="Ruta al config.json")
    args = parser.parse_args()

    cfg = args.config

    tmp = VLLaMA(config_path=cfg, auto_load=False)
    available = tmp.list_models()
    if not available:
        print("No hay modelos .gguf en el directorio configurado.")
        return

    print("Modelos disponibles:")
    for i, m in enumerate(available, 1):
        print(f"  {i}. {m}")

    def pick(prompt: str) -> str:
        while True:
            try:
                idx = int(input(prompt)) - 1
                if 0 <= idx < len(available):
                    return available[idx]
            except ValueError:
                pass
            print(f"Elegí entre 1 y {len(available)}")

    m1_file = pick("Modelo para personaje 1: ")
    m2_file = pick("Modelo para personaje 2: ")

    name_a = input("Nombre personaje 1: ").strip() or "Luna"
    name_b = input("Nombre personaje 2: ").strip() or "Pedro"
    topic = input("Tópico: ").strip() or "el sentido de la vida"
    turns = input("Turnos por personaje: ").strip()
    max_turns = int(turns) if turns.isdigit() else 6

    print(f"\nCargando {m1_file}...")
    llm_a = VLLaMA(config_path=cfg, model=m1_file, auto_load=True)
    print(f"Cargando {m2_file}...")
    llm_b = VLLaMA(config_path=cfg, model=m2_file, auto_load=True)

    dialogue: list[tuple[str, str]] = []

    print(f"\n--- {name_a} y {name_b} conversan sobre: {topic} ---\n")

    speaker = name_a
    llm = llm_a

    try:
        for turn in range(max_turns * 2):
            print(f"\033[36m{speaker}\033[0m: ", end="", flush=True)

            lines = [f"{s}: {t}" for s, t in dialogue[-8:]]

            if turn == 0:
                prompt = (
                    f"Tópico: {topic}\n\n"
                    f"{speaker} inicia la conversación.\n"
                    f"{speaker}:"
                )
            else:
                prompt = (
                    f"Tópico: {topic}\n\n"
                    + "\n".join(lines) + "\n\n"
                    f"{speaker}:"
                )

            res = llm.chat(
                system="",
                user=prompt,
                max_tokens=96,
                temperature=0.7,
            )

            reply = res.content.strip().split("\n")[0].strip()
            print(reply)
            dialogue.append((speaker, reply))

            speaker = name_b if speaker == name_a else name_a
            llm = llm_b if llm is llm_a else llm_a
            time.sleep(0.3)

    except KeyboardInterrupt:
        print("\n\nConversación detenida.")


if __name__ == "__main__":
    main()
