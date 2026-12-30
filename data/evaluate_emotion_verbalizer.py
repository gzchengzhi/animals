"""Evaluate held-out short emotional reactions with canonical fallback."""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from chat import generate_reply, load_sft_model
from concept.emotion import verify_emotion
from data.build_corpus import load_knowledge_base


def main():
    kb = load_knowledge_base(ROOT / "data" / "mcs_kb_expanded.json")
    model, tokenizer, config = load_sft_model(
        ROOT / "checkpoints" / "mcs_emotion_verbalizer.pt",
        ROOT / "checkpoints" / "mcs_emotion_verbalizer_tokenizer.json", "cpu")
    records = [json.loads(line) for line in
               (ROOT / "data" / "emotion" / "emotion_test.jsonl")
               .read_text(encoding="utf-8").splitlines() if line.strip()]
    records = [r for r in records if r["reaction_variant"] == 0]
    evaluated = []
    by_emotion = defaultdict(Counter)
    for record in records:
        result, emotion = record["answer_result"], record["emotion"]
        candidate = generate_reply(
            model, tokenizer, [record["messages"][0]],
            block_size=config["block_size"], device="cpu",
            knowledge_context=record["knowledge_context"],
            max_new_tokens=48, temperature=0, top_k=5,
        )
        accepted = verify_emotion(result, candidate, emotion, kb)
        final = candidate if accepted else record["messages"][-1]["content"]
        if not verify_emotion(result, final, emotion, kb):
            raise ValueError(f"最终回答未通过校验：{record['dialogue_id']}")
        by_emotion[emotion]["total"] += 1
        by_emotion[emotion]["accepted" if accepted else "fallback"] += 1
        evaluated.append({
            "question": record["messages"][0]["content"],
            "stimulus": record["stimulus"], "emotion": emotion,
            "candidate": candidate, "accepted": accepted,
            "final": final, "canonical": record["messages"][-1]["content"],
        })
    accepted = sum(x["accepted"] for x in evaluated)
    report = {
        "checkpoint": "checkpoints/mcs_emotion_verbalizer.pt",
        "split": "按问题隔离的 test；每个问题—反应组合取 variant 0",
        "unique_reaction_cases": len(evaluated), "accepted": accepted,
        "fallback": len(evaluated) - accepted,
        "acceptance_rate": round(accepted / max(1, len(evaluated)), 4),
        "final_answers_valid": len(evaluated),
        "by_emotion": {k: dict(v) for k, v in sorted(by_emotion.items())},
        "note": "通过表示事实约束和反应词约束均满足；自然度仍需结合候选文本人工判断。",
        "examples": evaluated,
    }
    output = ROOT / "data" / "emotion" / "evaluation.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "examples"},
                     ensure_ascii=False, indent=2))
    for item in evaluated:
        print(f"[{item['emotion']}] {item['question']} accepted={item['accepted']}")
        print("候选：" + item["candidate"])
        if not item["accepted"]:
            print("回退：" + item["final"])
    print(f"详细评估：{output}")


if __name__ == "__main__":
    main()
