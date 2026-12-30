"""Build concept-decided verbalization data for the expanded animal domain."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from concept import ConceptNetworkAdapter
from concept.answerer import answer_question
from data.build_dialogues import render_dialogue
from data.build_verbalizer import join, paraphrase as base_paraphrase
from data.knowledge import surface_name
from model.tokenizer import CharTokenizer


OUT = ROOT / "data" / "expanded"


def paraphrase(result, kb, variant):
    if variant == 0:
        return result["canonical_answer"]
    kind = result["answer_type"]
    facts = result.get("facts", [])
    if kind == "attribute" and facts:
        subject = result["expected_entities"][0]
        attribute = result["expected_entities"][1]
        if result["polarity"] > 0:
            return (f"是的，{subject}很{attribute}。" if variant == 1
                    else f"{subject}在 MCS 中具有{attribute}的特点。")
        return (f"不，{subject}不{attribute}。" if variant == 1
                else f"在 MCS 中，{subject}不{attribute}。")
    if kind == "reverse_attribute" and facts:
        attribute = facts[0]["object"]
        subjects = join(result["objects"])
        return (f"具有{attribute}这一属性的动物有{subjects}。" if variant == 1
                else f"{subjects}都具有{attribute}的特点。")
    if kind == "description" and facts:
        subject = facts[0]["subject"]
        attrs = join(result["objects"])
        return (f"在 MCS 中，{subject}具有以下特点：{attrs}。" if variant == 1
                else f"{subject}的特点包括{attrs}。")
    return base_paraphrase(result, kb, variant)


def question_specs(kb, adapter):
    specs = []

    def add(question, intent, group, history=None):
        specs.append({
            "question": question,
            "intent": intent,
            "template_group": group,
            "history": list(history or []),
        })

    animals = [name for name, e in kb["entities"].items() if e["kind"] == "动物"]
    attributes = [name for name, e in kb["entities"].items() if e["kind"] == "属性"]
    for item in kb["positive_facts"] + kb["negative_facts"]:
        s, r, o = item["subject"], item["relation"], item["object"]
        if r in ("吃", "追", "赶", "抓"):
            question = f"{surface_name(kb, s)}{r}{surface_name(kb, o)}吗？"
            add(question, "binary", f"binary:{r}")

    for name in animals:
        shown = surface_name(kb, name)
        for category in kb["categories"]:
            add(f"{shown}是{category}吗？", "category", "category:check")
        for attribute in attributes:
            add(f"{shown}{attribute}吗？", "attribute", "attribute:check")

        diet = adapter.find_evidence(subject=name, relation="吃", value=True)
        if diet:
            add(f"{shown}吃什么？", "diet", "diet:what")
            add(f"告诉我{shown}吃什么。", "diet", "diet:tell")
        for relation in ("追", "赶", "抓"):
            evidence = adapter.find_evidence(subject=name, relation=relation, value=True)
            if evidence:
                add(f"{shown}会{relation}什么？", "action", f"action:{relation}:what")
                add(f"{shown}会{relation}谁？", "action", f"action:{relation}:who")
        attrs = adapter.find_evidence(subject=name, relation="具有", value=True)
        if attrs:
            add(f"描述一下{shown}", "description", "description:describe")
            add(f"{shown}怎么样？", "description", "description:how")

    objects = list(dict.fromkeys(
        f["object"] for f in kb["positive_facts"] if f["relation"] == "吃"))
    for obj in objects:
        shown = surface_name(kb, obj)
        add(f"谁吃{shown}？", "reverse_diet", "reverse:who")
        add(f"哪些动物吃{shown}？", "reverse_diet", "reverse:which")
    for attribute in attributes:
        add(f"哪些动物很{attribute}？", "reverse_attribute", "reverse_attribute:which")
        add(f"什么动物{attribute}？", "reverse_attribute", "reverse_attribute:what")

    for item in kb["negative_facts"]:
        if item["relation"] != "吃":
            continue
        name = item["subject"]
        diet = adapter.find_evidence(subject=name, relation="吃", value=True)
        if not diet:
            continue
        shown = surface_name(kb, name)
        previous_question = f"{shown}吃什么？"
        previous_answer = answer_question(adapter, kb, previous_question)
        history = [
            {"role": "user", "content": previous_question},
            {"role": "assistant", "content": previous_answer["canonical_answer"]},
        ]
        question = f"它吃{surface_name(kb, item['object'])}吗？"
        add(question, "coreference", "coreference:negative", history)

    add("狮子吃什么？", "unknown_entity", "unknown:lion")
    add("熊猫吃什么？", "unknown_entity", "unknown:panda")
    add("狗饿了会干什么？", "unsupported", "unsupported:state")
    return specs


def write_jsonl(path, records):
    path.write_text("".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8")


def main():
    kb = json.loads((ROOT / "data" / "mcs_kb_expanded.json").read_text(encoding="utf-8"))
    adapter = ConceptNetworkAdapter.from_kb(kb)
    specs = question_specs(kb, adapter)
    by_intent = defaultdict(list)
    for spec in specs:
        by_intent[spec["intent"]].append(spec)

    split_specs = {"train": [], "validation": [], "test": []}
    rng = random.Random(20261228)
    for intent, items in sorted(by_intent.items()):
        rng.shuffle(items)
        for index, spec in enumerate(items):
            bucket = index % 10
            split = "train" if bucket < 6 else "validation" if bucket < 8 else "test"
            split_specs[split].append(spec)

    OUT.mkdir(parents=True, exist_ok=True)
    outputs = {"train": [], "validation": [], "test": []}
    seen = set()
    for split, items in split_specs.items():
        for spec_index, spec in enumerate(items):
            history = list(spec["history"])
            result = answer_question(adapter, kb, spec["question"], history)
            for variant in range(3):
                answer = paraphrase(result, kb, variant)
                messages = history + [
                    {"role": "user", "content": spec["question"]},
                    {"role": "assistant", "content": answer},
                ]
                text = render_dialogue(messages, result["canonical_answer"])
                if text in seen:
                    continue
                seen.add(text)
                outputs[split].append({
                    "domain": "MCS-expanded",
                    "primary_intent": "verbalizer_" + result["answer_type"],
                    "template_group": spec["template_group"],
                    "messages": messages,
                    "supporting_facts": result["facts"],
                    "answer_result": result,
                    "grounded": True,
                    "knowledge_context": result["canonical_answer"],
                    "supervise_last_assistant_only": True,
                    "verbalizer_variant": variant,
                    "split": split,
                    "dialogue_id": f"expanded-{split}-{spec_index:04d}-v{variant}",
                    "text": text,
                })

    all_records = [r for records in outputs.values() for r in records]
    pretrain_path = ROOT / "data" / "pretrain.txt"
    base_text = pretrain_path.read_text(encoding="utf-8")
    tokenizer = CharTokenizer(texts=[base_text] + [r["text"] for r in all_records])
    max_tokens = 0
    for record in all_records:
        ids = tokenizer.encode(record["text"], strict=True)
        if tokenizer.decode(ids) != record["text"]:
            raise ValueError(f"编码往返失败：{record['dialogue_id']}")
        max_tokens = max(max_tokens, len(ids))
    if max_tokens > 128:
        raise ValueError(f"扩展样本超过 128 token：{max_tokens}")

    stats = {"splits": {}, "intents": {}, "vocab_size": tokenizer.vocab_size,
             "max_dialogue_tokens": max_tokens, "source_questions": len(specs)}
    for split, records in outputs.items():
        write_jsonl(OUT / f"verbalizer_{split}.jsonl", records)
        stats["splits"][split] = len(records)
        stats["intents"][split] = dict(sorted(Counter(
            r["primary_intent"] for r in records).items()))
    tokenizer.save(OUT / "tokenizer.json")
    (OUT / "pretrain.txt").write_text(
        base_text + "\n" + "\n".join(r["messages"][-1]["content"] for r in all_records),
        encoding="utf-8")
    (OUT / "verbalizer_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
