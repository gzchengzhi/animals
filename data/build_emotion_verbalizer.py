"""Build short stimulus + reaction-type → emotional answer training records."""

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
from concept.emotion import (
    EMOTIONS, auto_emotion, classify_stimulus, reaction_text,
    render_emotion_context, verify_emotion)
from data.build_dialogues import render_dialogue
from data.knowledge import surface_name
from model.tokenizer import CharTokenizer


OUT = ROOT / "data" / "emotion"
BLOCK_SIZE = 256


def write_jsonl(path, records):
    path.write_text("".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8")


def question_specs(kb):
    questions = []
    for fact in kb["positive_facts"] + kb["negative_facts"]:
        s, r, o = fact["subject"], fact["relation"], fact["object"]
        if r in ("吃", "追", "赶", "抓"):
            questions.append(f"{surface_name(kb, s)}{r}{surface_name(kb, o)}吗？")
        elif r == "具有":
            questions.append(f"{surface_name(kb, s)}{o}吗？")
    for name, entity in kb["entities"].items():
        if entity["kind"] == "动物":
            for category in entity.get("categories", []):
                questions.append(f"{surface_name(kb, name)}是{category}吗？")
    questions.extend([
        "小鱼胆小吗？", "小牛可爱吗？", "老虎吃小猫吗？", "小鱼是植食者吗？",
    ])
    questions = list(dict.fromkeys(questions))
    return [(q, None) for q in questions]


def main():
    kb = json.loads((ROOT / "data" / "mcs_kb_expanded.json").read_text(encoding="utf-8"))
    adapter = ConceptNetworkAdapter.from_kb(kb)
    specs = question_specs(kb)
    grouped = defaultdict(list)
    compatible = {
        "强大能力": ("praise", "surprise", "joy"),
        "灵巧能力": ("praise", "surprise", "joy"),
        "亲和属性": ("joy", "praise", "surprise"),
        "危险属性": ("fear", "surprise"),
        "捕食或追逐": ("fear", "surprise"),
        "威胁解除": ("joy", "surprise", "neutral"),
        "危险否定": ("neutral", "joy"),
        "类别发现": ("surprise", "joy"),
        "普通属性": ("neutral", "surprise"),
        "普通事实": ("neutral", "surprise"),
        "信息空缺": ("neutral",),
    }
    for question, requested in specs:
        result = answer_question(adapter, kb, question)
        stimulus = classify_stimulus(result, kb)
        emotions = (requested,) if requested else compatible.get(
            stimulus, (auto_emotion(stimulus),))
        for emotion in emotions:
            grouped[question].append((result, stimulus, emotion))

    rng = random.Random(20261229)
    questions = list(grouped)
    rng.shuffle(questions)
    split_for = {}
    for index, question in enumerate(questions):
        bucket = index % 10
        split_for[question] = "train" if bucket < 6 else "validation" if bucket < 8 else "test"

    outputs = {"train": [], "validation": [], "test": []}
    for question, items in grouped.items():
        split = split_for[question]
        for result, stimulus, emotion in items:
            for variant in range(3):
                answer = reaction_text(result, emotion, variant)
                if not verify_emotion(result, answer, emotion, kb):
                    raise ValueError(f"标准情绪回答未通过校验：{question}/{emotion}/{answer}")
                context = render_emotion_context(result, emotion, stimulus)
                messages = [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
                record = {
                    "domain": "MCS-short-emotional-reactions",
                    "primary_intent": f"emotion:{emotion}",
                    "template_group": f"stimulus:{stimulus}",
                    "question_group": question,
                    "stimulus": stimulus,
                    "emotion": emotion,
                    "messages": messages,
                    "supporting_facts": result["facts"],
                    "answer_result": result,
                    "grounded": True,
                    "knowledge_context": context,
                    "supervise_last_assistant_only": True,
                    "reaction_variant": variant,
                    "split": split,
                    "dialogue_id": f"emotion-{split}-{len(outputs[split]):04d}-v{variant}",
                }
                record["text"] = render_dialogue(messages, context)
                outputs[split].append(record)

    all_records = [r for records in outputs.values() for r in records]
    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer = CharTokenizer(texts=[r["text"] for r in all_records])
    max_tokens = max(len(tokenizer.encode(r["text"], strict=True)) - 1 for r in all_records)
    if max_tokens > BLOCK_SIZE:
        raise ValueError(f"情绪样本超过 {BLOCK_SIZE} token：{max_tokens}")
    for split, records in outputs.items():
        write_jsonl(OUT / f"emotion_{split}.jsonl", records)
    tokenizer.save(OUT / "tokenizer.json")
    (OUT / "pretrain.txt").write_text(
        "\n".join(r["messages"][-1]["content"] for r in all_records), encoding="utf-8")
    stats = {
        "source_questions": len(grouped),
        "reaction_specs": sum(len(items) for items in grouped.values()),
        "splits": {k: len(v) for k, v in outputs.items()},
        "emotions": dict(sorted(Counter(r["emotion"] for r in all_records).items())),
        "vocab_size": tokenizer.vocab_size, "block_size": BLOCK_SIZE,
        "max_model_input_tokens": max_tokens,
        "split_policy": "按 question_group 切分，同一问题的反应和措辞变体不跨集合",
    }
    (OUT / "emotion_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
