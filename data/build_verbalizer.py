"""
data/build_verbalizer.py
========================
Build answer-to-language training pairs from deterministic KB answers.

The model sees the canonical answer inside <facts>. It only learns to paraphrase;
it never decides the answer. All text is checked against the existing tokenizer
so pretrained embedding shapes remain compatible.
"""

import argparse
from collections import Counter
import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from answer_engine import answer_question
from data.build_corpus import load_knowledge_base
from data.build_dialogues import render_dialogue
from data.dialogue_dataset import read_dialogue_jsonl
from model.tokenizer import CharTokenizer


HERE = os.path.dirname(os.path.abspath(__file__))


def names(result, kb, full=False):
    entities = result.get("objects", [])
    if full:
        from data.knowledge import surface_name
        return [surface_name(kb, name) for name in entities]
    return list(entities)


def join(items):
    items = list(items)
    if len(items) == 1:
        return items[0]
    return "、".join(items[:-1]) + "和" + items[-1]


def paraphrase(result, kb, variant):
    canonical = result["canonical_answer"]
    if variant == 0 or result["answer_type"] == "unsupported":
        return canonical

    kind = result["answer_type"]
    facts = result["facts"]
    if kind == "diet":
        subject = facts[0]["subject"]
        objects = join(names(result, kb))
        if variant == 1:
            return f"在 MCS 中，{subject}可以吃{objects}。"
        return f"{subject}的食物包括{objects}。"

    if kind == "reverse_diet":
        obj = facts[0]["object"]
        subjects = join(names(result, kb))
        if variant == 1:
            return f"知识库中，吃{obj}的动物有{subjects}。"
        return f"{subjects}都吃{obj}。"

    if kind == "action":
        fact = facts[0]
        subject, relation = fact["subject"], fact["relation"]
        objects = join(names(result, kb))
        if variant == 1:
            return f"{subject}会{relation}{objects}。"
        return f"知识库记录了{subject}{relation}{objects}。"

    if kind == "binary":
        fact = facts[0]
        s, r, o = fact["subject"], fact["relation"], fact["object"]
        if result["polarity"] > 0:
            if variant == 1:
                return f"是的，{s}{r}{o}。"
            return f"对，{s}会{r}{o}。"
        if r == "吃":
            if variant == 1:
                return f"不，{s}不吃{o}。"
            return f"在 MCS 中，{s}不吃{o}。"
        if variant == 1:
            return f"不，{s}不会{r}{o}。"
        return f"在 MCS 中，{s}不会{r}{o}。"

    if kind == "category":
        subject = result["expected_entities"][0]
        category = next(c for c in kb["categories"] if c in result["question"])
        if result["polarity"] > 0:
            if variant == 1:
                return f"是的，{subject}属于{category}。"
            return f"{subject}在 MCS 中属于{category}。"
        if variant == 1:
            return f"不，{subject}不是{category}。"
        return f"{subject}在 MCS 中不属于{category}。"

    if kind == "unknown_entity":
        unknown = result["unknown_name"]
        if variant == 1:
            return f"知识库没有{unknown}的记录。"
        return f"我不知道{unknown}吃什么。"

    if result["status"] == "unknown":
        if variant == 1:
            return "知识库没有记录，不能确定。"
        return "我不知道，知识库没有记录。"
    return canonical


def build_records(kb, data_dir):
    output = {"train": [], "validation": [], "test": []}
    seen = set()
    skipped = Counter()
    for split in output:
        path = os.path.join(data_dir, f"dialogue_{split}.jsonl")
        for record in read_dialogue_jsonl(path):
            messages = record["messages"]
            for assistant_index in range(1, len(messages), 2):
                history = copy.deepcopy(messages[:assistant_index])
                question = history[-1]["content"]
                result = answer_question(kb, question, history[:-1])
                if result["status"] == "unsupported":
                    skipped[split] += 1
                    continue
                for variant in range(3):
                    answer = paraphrase(result, kb, variant)
                    example_messages = copy.deepcopy(history)
                    example_messages.append({"role": "assistant", "content": answer})
                    text = render_dialogue(example_messages, result["canonical_answer"])
                    if text in seen:
                        continue
                    seen.add(text)
                    output[split].append({
                        "domain": "MCS",
                        "primary_intent": "verbalizer_" + result["answer_type"],
                        "template_group": record["template_group"],
                        "messages": example_messages,
                        "supporting_facts": result["facts"],
                        "answer_result": result,
                        "grounded": True,
                        "knowledge_context": result["canonical_answer"],
                        "supervise_last_assistant_only": True,
                        "verbalizer_variant": variant,
                        "split": split,
                        "dialogue_id": (
                            f"verbalize-{record['dialogue_id']}-turn{assistant_index // 2 + 1}-v{variant}"
                        ),
                        "text": text,
                    })
    return output, skipped


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", default=os.path.join(HERE, "mcs_kb.json"))
    parser.add_argument("--data-dir", default=HERE)
    args = parser.parse_args()

    kb = load_knowledge_base(args.kb)
    outputs, skipped = build_records(kb, args.data_dir)
    tokenizer = CharTokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))
    stats = {"splits": {}, "intents": {}, "skipped_unsupported": dict(skipped)}

    for split, records in outputs.items():
        for record in records:
            tokenizer.encode(record["text"], strict=True)
        write_jsonl(os.path.join(args.data_dir, f"verbalizer_{split}.jsonl"), records)
        stats["splits"][split] = len(records)
        stats["intents"][split] = dict(sorted(Counter(
            r["primary_intent"] for r in records
        ).items()))

    with open(os.path.join(args.data_dir, "verbalizer_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
