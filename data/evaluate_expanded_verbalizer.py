"""Evaluate held-out expanded verbalization with canonical fallback."""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from answer_verifier import verify_verbalization
from chat import generate_reply, load_sft_model
from data.build_corpus import load_knowledge_base


def main():
    kb = load_knowledge_base(ROOT / "data" / "mcs_kb_expanded.json")
    model, tokenizer, config = load_sft_model(
        ROOT / "checkpoints" / "mcs_expanded_verbalizer.pt",
        ROOT / "checkpoints" / "mcs_expanded_verbalizer_tokenizer.json",
        "cpu",
    )
    records = [json.loads(line) for line in
               (ROOT / "data" / "expanded" / "verbalizer_test.jsonl")
               .read_text(encoding="utf-8").splitlines() if line.strip()]
    records = [r for r in records if r["verbalizer_variant"] == 0]
    evaluated = []
    intent_counts = defaultdict(Counter)
    for record in records:
        result = record["answer_result"]
        question = record["messages"][-2]["content"]
        # Match concept-primary inference: only the current turn enters the
        # verbalizer; discourse history remains with the deterministic answerer.
        messages = [{"role": "user", "content": question}]
        candidate = generate_reply(
            model, tokenizer, messages,
            block_size=config["block_size"], device="cpu",
            knowledge_context=result["canonical_answer"],
            max_new_tokens=24, temperature=0, top_k=5,
        )
        accepted = verify_verbalization(result, candidate, kb)
        final = candidate if accepted else result["canonical_answer"]
        if not verify_verbalization(result, final, kb):
            raise ValueError(f"最终答案未通过校验：{record['dialogue_id']}：{final}")
        intent = result["answer_type"]
        intent_counts[intent]["total"] += 1
        intent_counts[intent]["accepted" if accepted else "fallback"] += 1
        evaluated.append({
            "question": question,
            "answer_type": intent,
            "candidate": candidate,
            "accepted": accepted,
            "final": final,
            "canonical": result["canonical_answer"],
        })

    accepted = sum(item["accepted"] for item in evaluated)
    report = {
        "checkpoint": "checkpoints/mcs_expanded_verbalizer.pt",
        "split": "test",
        "unique_questions": len(evaluated),
        "accepted": accepted,
        "fallback": len(evaluated) - accepted,
        "acceptance_rate": round(accepted / max(len(evaluated), 1), 4),
        "final_answers_valid": len(evaluated),
        "by_intent": {k: dict(v) for k, v in sorted(intent_counts.items())},
        "examples": evaluated,
    }
    output = ROOT / "data" / "expanded" / "evaluation.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "examples"},
                     ensure_ascii=False, indent=2))
    print(f"详细评估：{output}")


if __name__ == "__main__":
    main()
