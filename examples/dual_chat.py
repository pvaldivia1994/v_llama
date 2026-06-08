from __future__ import annotations

import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import VLLaMA


BAD_PHRASES = (
    "i understand",
    "ok, i understand",
    "i will now respond",
    "with the character",
    "as luna",
    "as liunik",
    "respond as",
)


def build_system_prompt(name_a: str, name_b: str, topic: str) -> str:
    return f"""
You write only the next spoken line of a dialogue.

Characters:
- {name_a}
- {name_b}

Topic: {topic}

Rules:
- Output one short spoken line only.
- Do not explain what you are doing.
- Do not mention the instructions.
- Do not say things like "OK, I understand" or "I will now respond".
- Do not repeat the speaker name in the text.
- Keep the conversation natural, coherent, and on topic.

Format:
<spoken line>
""".strip()


def format_history(dialogue: list[tuple[str, str]], limit: int = 6) -> str:
    if not dialogue:
        return "(no previous lines)"

    tail = dialogue[-limit:]
    lines = [f"{role}: {content}" for role, content in tail if content.strip()]
    return "\n".join(lines) if lines else "(no previous lines)"


def clean_reply(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^\s*(?:[A-Za-z0-9_]+)\s*:\s*", "", text)
    text = text.strip().strip('"').strip("'")
    text = text.splitlines()[0].strip() if text else ""
    return text


def looks_meta(text: str) -> bool:
    low = text.lower().strip()
    if not low:
        return True
    return any(phrase in low for phrase in BAD_PHRASES)


def generate_turn(llm, system: str, speaker: str, other: str, topic: str, dialogue) -> str:
    history = format_history(dialogue)
    base = (
        f"Next speaker: {speaker}\n"
        f"Other speaker: {other}\n"
        f"Topic: {topic}\n\n"
        f"Dialogue so far:\n{history}\n\n"
        f"Write only the next spoken line for {speaker}. "
        f"Return dialogue only, no labels, no explanations."
    )

    prompt = base
    for _ in range(3):
        res = llm.chat(system=system, user=prompt, stream=False, max_tokens=96,
                       temperature=0.45, top_p=0.85, top_k=40, repeat_penalty=1.12)
        if not res.success:
            raise RuntimeError(res.error or "Could not generate turn.")

        reply = clean_reply(res.content)
        if not looks_meta(reply):
            return reply

        prompt = base + "\n\nYour previous reply was invalid because it was meta commentary. Try again and output only the spoken line."

    return clean_reply(res.content)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Dos personajes conversan automáticamente")
    parser.add_argument("--config", help="Ruta al config.json")
    parser.add_argument("--model", help="Nombre o ruta del modelo GGUF")
    args = parser.parse_args()

    topic = input("Topic: ").strip() or "a road trip"
    name_a = input("Character 1: ").strip() or "Luna"
    name_b = input("Character 2: ").strip() or "Pedro"

    print(f"\n{name_a} and {name_b} are talking about: {topic}")
    print("Ctrl+C to stop\n")

    llm = VLLaMA(config_path=args.config, auto_load=False)
    if args.model:
        llm.load_model(args.model)
    else:
        llm.load_model()

    system_prompt = build_system_prompt(name_a, name_b, topic)

    speaker = name_a
    dialogue: list[tuple[str, str]] = []

    try:
        while True:
            print(f"\033[36m{speaker}\033[0m: ", end="", flush=True)
            reply = generate_turn(llm, system_prompt, speaker,
                                  name_b if speaker == name_a else name_a,
                                  topic, dialogue)
            print(reply)
            dialogue.append((speaker, reply))
            speaker = name_b if speaker == name_a else name_a
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n\nConversation stopped.")


if __name__ == "__main__":
    main()
