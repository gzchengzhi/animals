"""
data/build_pretrain.py
======================
Build deduplicated, traceable MCS pretraining data from the curated KB.

Outputs:
    data/pretrain.txt       Plain text for next-token language-model training
    data/pretrain.jsonl     Text plus type, template group, and source facts
    data/pretrain_stats.json
"""

import argparse
from collections import Counter
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.build_corpus import load_knowledge_base, validate_knowledge_base


HERE = os.path.dirname(os.path.abspath(__file__))


def triple(fact, value=True):
    return {
        "subject": fact["subject"],
        "relation": fact["relation"],
        "object": fact["object"],
        "value": value,
    }


def add_record(records, seen, text, record_type, group, facts=None):
    text = text.strip()
    if not text or text in seen:
        return
    seen.add(text)
    records.append({
        "text": text,
        "record_type": record_type,
        "template_group": group,
        "supporting_facts": facts or [],
    })


def display_name(kb, name, alias_variant):
    aliases = kb["entities"][name]["aliases"]
    return aliases[alias_variant % len(aliases)]


def positive_paraphrases(kb, fact, alias_variant):
    s = display_name(kb, fact["subject"], alias_variant)
    o = display_name(kb, fact["object"], alias_variant)
    r = fact["relation"]
    if r == "吃":
        return [
            f"{s}吃{o}。",
            f"{s}会吃{o}。",
            f"在这个小型生态系统中，{s}以{o}为食。",
            f"{o}是{s}的食物之一。",
            f"{s}的食物包括{o}。",
        ]
    if r == "追":
        return [
            f"{s}追{o}。",
            f"{s}会追逐{o}。",
            f"在这个小型生态系统中，{s}会追{o}。",
            f"{o}可能被{s}追赶。",
            f"追逐{o}是{s}的一种行为。",
        ]
    if r == "抓":
        return [
            f"{s}抓{o}。",
            f"{s}会抓{o}。",
            f"在这个小型生态系统中，{s}会捕捉{o}。",
            f"{o}可能被{s}抓住。",
            f"{s}具有捕捉{o}的行为。",
        ]
    if r == "赶":
        return [
            f"{s}赶{o}。",
            f"{s}会驱赶{o}。",
            f"在这个小型生态系统中，{s}会赶{o}。",
            f"{o}可能被{s}赶到别处。",
            f"驱赶{o}是{s}的一种行为。",
        ]
    raise ValueError(f"未知关系：{r}")


def negative_paraphrases(kb, fact, alias_variant):
    s = display_name(kb, fact["subject"], alias_variant)
    o = display_name(kb, fact["object"], alias_variant)
    r = fact["relation"]
    if r == "吃":
        return [
            f"{s}不吃{o}。",
            f"在 MCS 的设定中，{s}不吃{o}。",
            f"{o}不是{s}在这里的食物。",
        ]
    return [
        f"{s}不会{r}{o}。",
        f"在 MCS 的设定中，{s}不会{r}{o}。",
        f"{s}{r}{o}这一说法不符合这里的事实。",
    ]


def build_records(kb):
    validate_knowledge_base(kb)
    records = []
    seen = set()

    for fact in kb["positive_facts"]:
        source = [triple(fact, True)]
        for alias_variant in range(3):
            for index, text in enumerate(positive_paraphrases(kb, fact, alias_variant)):
                add_record(
                    records, seen, text, "positive_fact",
                    f"positive_{fact['relation']}_{index}", source,
                )

    for fact in kb["negative_facts"]:
        source = [triple(fact, False)]
        for alias_variant in range(2):
            for index, text in enumerate(negative_paraphrases(kb, fact, alias_variant)):
                add_record(
                    records, seen, text, "negative_fact",
                    f"negative_{fact['relation']}_{index}", source,
                )

    for name, entity in kb["entities"].items():
        add_record(
            records, seen, f"{name}属于{entity['kind']}。",
            "kind", "kind_statement",
        )
        for alias in entity["aliases"]:
            if alias != name:
                add_record(
                    records, seen, f"{alias}是{name}的另一种称呼。",
                    "alias", "alias_statement",
                )
        for category in entity["categories"]:
            for index, text in enumerate((
                f"{name}是{category}。",
                f"{name}属于{category}。",
                f"在 MCS 中，{name}被归为{category}。",
            )):
                add_record(
                    records, seen, text, "category", f"category_{index}",
                )

    animals = [
        name for name, entity in kb["entities"].items()
        if entity["kind"] == "动物"
    ]
    for name in animals:
        for state, rule in kb["states"].items():
            add_record(
                records, seen,
                rule["predicative_template"].format(entity=name),
                "state", f"state_{state}",
            )
            add_record(
                records, seen,
                f"{state}{name}是处于{state}状态的{name}。",
                "state", f"state_explanation_{state}",
            )

    # Short connected passages derived only from existing positive facts.
    positives = kb["positive_facts"]
    for first in positives:
        for second in positives:
            if first["relation"] == "追" and second["relation"] == "抓":
                if first["subject"] == second["subject"] and first["object"] == second["object"]:
                    s = first["subject"]
                    o = first["object"]
                    text = f"饿{s}追{o}，随后{s}抓{o}。"
                    add_record(
                        records, seen, text, "connected_passage", "chase_then_catch",
                        [triple(first), triple(second)],
                    )
            if (
                first["subject"] == second["subject"]
                and first["relation"] == second["relation"] == "吃"
                and first["object"] < second["object"]
            ):
                s = first["subject"]
                text = f"{s}吃{first['object']}，也吃{second['object']}。"
                add_record(
                    records, seen, text, "connected_passage", "shared_diet",
                    [triple(first), triple(second)],
                )

    add_record(
        records, seen,
        "肥和饿都可以描述动物的状态，但不能据此判断动物的永久类别。",
        "principle", "state_principle",
    )
    add_record(
        records, seen,
        "知识库没有记录的关系属于未收录信息，不能自动视为明确否定。",
        "principle", "unknown_principle",
    )
    return records


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for index, record in enumerate(records):
            record = dict(record)
            record["id"] = f"pretrain-{index:06d}"
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", default=os.path.join(HERE, "mcs_kb.json"))
    parser.add_argument("--output-dir", default=HERE)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    kb = load_knowledge_base(args.kb)
    records = build_records(kb)
    random.Random(args.seed).shuffle(records)
    os.makedirs(args.output_dir, exist_ok=True)

    text_path = os.path.join(args.output_dir, "pretrain.txt")
    jsonl_path = os.path.join(args.output_dir, "pretrain.jsonl")
    stats_path = os.path.join(args.output_dir, "pretrain_stats.json")

    with open(text_path, "w", encoding="utf-8") as f:
        f.write("\n".join(record["text"] for record in records))
    write_jsonl(jsonl_path, records)

    type_counts = Counter(record["record_type"] for record in records)
    stats = {
        "records": len(records),
        "unique_texts": len({record["text"] for record in records}),
        "characters_including_newlines": sum(len(r["text"]) for r in records) + len(records) - 1,
        "record_types": dict(sorted(type_counts.items())),
        "template_groups": len({record["template_group"] for record in records}),
        "seed": args.seed,
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"预训练文本：{text_path}")
    print(f"可追溯数据：{jsonl_path}")


if __name__ == "__main__":
    main()
