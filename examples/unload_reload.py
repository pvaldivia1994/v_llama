from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import VLLaMA


def heavy_processing(seconds: int):
    """Simula una tarea pesada que necesita toda la VRAM."""
    print(f"  Procesando durante {seconds}s...", end="", flush=True)
    time.sleep(seconds)
    print(" hecho")


def main():
    print("=== Demo: descargar modelo, procesar, recargar ===\n")

    llm = VLLaMA(auto_load=False)
    llm.load_model()

    print(f"Modelo cargado: {llm.model_name}")

    history: list[dict] = []

    res = llm.chat(system="Eres un asistente útil.", user="Hola, recordá mi nombre: Juan")
    print(f"Assistant: {res.content}")
    history.append({"role": "user", "content": "Hola, recordá mi nombre: Juan"})
    history.append({"role": "assistant", "content": res.content})

    print("\n--- Descargando modelo (libera VRAM) ---")
    llm.unload_model()
    print(f"  Modelo cargado: {llm.model_loaded}")
    print(f"  VRAM liberada para otras tareas\n")

    heavy_processing(5)

    print(f"\n--- Recargando modelo ---")
    llm.load_model()
    print(f"  Modelo cargado: {llm.model_loaded}")

    res = llm.chat(
        system="Eres un asistente útil.",
        user="Cómo me llamo?",
        history=history,
    )
    print(f"Assistant: {res.content}")


if __name__ == "__main__":
    main()
