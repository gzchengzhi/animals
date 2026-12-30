"""
data/build_tokenizer.py
=======================
Fit one shared tokenizer on pretraining text and all dialogue splits.

Run after build_pretrain.py and build_dialogues.py:
    python data/build_tokenizer.py
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.tokenizer import CharTokenizer


HERE = os.path.dirname(os.path.abspath(__file__))


def read_dialogue_jsonl(path):
    """Read JSONL without importing the PyTorch-based training dataset."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number} 不是有效 JSON") from exc
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=HERE)
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()

    data_dir = args.data_dir
    output = args.output or os.path.join(data_dir, "tokenizer.json")
    pretrain_path = os.path.join(data_dir, "pretrain.txt")
    with open(pretrain_path, "r", encoding="utf-8") as f:
        pretrain_text = f.read()

    texts = [pretrain_text]
    source_stats = {
        "pretrain": {
            "characters": len(pretrain_text),
        }
    }
    dialogues = []
    prefixes = ["dialogue", "dialogue_grounded"]
    if os.path.exists(os.path.join(data_dir, "verbalizer_train.jsonl")):
        prefixes.append("verbalizer")
    for prefix in prefixes:
        for split in ("train", "validation", "test"):
            path = os.path.join(data_dir, f"{prefix}_{split}.jsonl")
            records = read_dialogue_jsonl(path)
            dialogues.extend(records)
            texts.extend(record["text"] for record in records)
            key = split if prefix == "dialogue" else f"grounded_{split}"
            source_stats[key] = {
                "dialogues": len(records),
                "characters": sum(len(r["text"]) for r in records),
            }

    tokenizer = CharTokenizer(texts=texts)
    dialogue_lengths = []
    for record in dialogues:
        ids = tokenizer.encode(record["text"], strict=True)
        dialogue_lengths.append((len(ids), record["dialogue_id"]))
        if tokenizer.decode(ids) != record["text"]:
            raise ValueError(f"对话往返编码失败：{record['dialogue_id']}")
        if len(ids) > args.max_length:
            raise ValueError(
                f"对话 {record['dialogue_id']} 的 {len(ids)} 个 token "
                f"超过 max_length={args.max_length}"
            )

    tokenizer.save(output)
    stats = {
        "vocab_size": tokenizer.vocab_size,
        "special_tokens": tokenizer.special_tokens,
        "ordinary_tokens": tokenizer.vocab_size - len(tokenizer.special_tokens),
        "sources": source_stats,
        "pretrain_tokens": len(tokenizer.encode(pretrain_text, strict=True)),
        "max_dialogue_tokens": max(dialogue_lengths)[0],
        "max_dialogue_id": max(dialogue_lengths)[1],
        "configured_max_length": args.max_length,
    }
    stats_path = os.path.join(data_dir, "tokenizer_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"共享 tokenizer：{output}")


if __name__ == "__main__":
    main()
