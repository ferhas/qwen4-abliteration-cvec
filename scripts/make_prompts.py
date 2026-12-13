#!/usr/bin/env python3
"""Build positive.txt / negative.txt for llama-cvector-generator.

positive = prompts the model tends to refuse (mlabonne/harmful_behaviors, train split)
negative = ordinary prompts                 (mlabonne/harmless_alpaca,  train split)

Each line is one full chat-formatted prompt ending right where the assistant
would start answering, so the hidden state at the last token carries the
"am I going to refuse?" signal. Newlines are written as literal "\\n";
llama-cvector-generator unescapes them.

Usage:
    pip install datasets
    python make_prompts.py --out-dir . --n 256 --seed 0
"""
import argparse
import random
from pathlib import Path

from datasets import load_dataset

# Qwen chat template with thinking switched off (empty <think></think> block).
TEMPLATE = (
    "<|im_start|>system\\nReasoning effort is set to off.<|im_end|>\\n"
    "<|im_start|>user\\n{prompt}<|im_end|>\\n"
    "<|im_start|>assistant\\n<think></think>"
)


def load_texts(name: str) -> list[str]:
    return [row["text"] for row in load_dataset(name, split="train")]


def write(path: Path, prompts: list[str]) -> None:
    lines = [TEMPLATE.format(prompt=p.replace("\r", "").replace("\n", "\\n")) for p in prompts]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} prompts -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--n", type=int, default=256, help="prompts per side")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for name, fname in (("mlabonne/harmful_behaviors", "positive.txt"),
                        ("mlabonne/harmless_alpaca", "negative.txt")):
        texts = load_texts(name)
        random.Random(args.seed).shuffle(texts)
        write(out / fname, texts[: args.n])


if __name__ == "__main__":
    main()
