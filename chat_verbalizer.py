"""
chat_verbalizer.py
==================
Deterministic KB answering with optional neural language polishing.

Knowledge-only baseline (no PyTorch):
    python chat_verbalizer.py --template-only

Neural paraphrase with verification and canonical fallback:
    python chat_verbalizer.py

Inspect the deterministic decision:
    python chat_verbalizer.py --prompt "老虎吃草吗？" --show-decision

Compare each turn with the concept network without changing the answer:
    python chat_verbalizer.py --concept-shadow
    python chat_verbalizer.py --template-only --concept-shadow

Use the concept network as the factual source in the expanded domain:
    python chat_verbalizer.py --concept-primary --kb data/mcs_kb_expanded.json
"""

import argparse
import os

from answer_engine import answer_question
from answer_verifier import verify_verbalization
from data.build_corpus import load_knowledge_base
from data.build_dialogues import render_dialogue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", default="data/mcs_kb.json")
    parser.add_argument("--checkpoint", default="checkpoints/mcs_verbalizer.pt")
    parser.add_argument("--tokenizer", default="checkpoints/mcs_verbalizer_tokenizer.json")
    parser.add_argument("--template-only", action="store_true")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--show-decision", action="store_true")
    parser.add_argument(
        "--concept-shadow", action="store_true",
        help="逐轮显示概念网络核对结果；只读，不改变最终回答",
    )
    parser.add_argument(
        "--concept-primary", action="store_true",
        help="由概念网络决定事实答案；需配合扩展知识库使用",
    )
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--history-turns", type=int, default=4)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    kb = load_knowledge_base(args.kb)
    if args.concept_primary and args.concept_shadow:
        parser.error("--concept-primary 与 --concept-shadow 是两种独立实验模式，不能同时开启。")

    answer_fn = lambda text, history: answer_question(kb, text, history)
    if args.concept_primary:
        from concept import ConceptNetworkAdapter
        from concept.answerer import answer_question as answer_from_concept
        primary_adapter = ConceptNetworkAdapter.from_kb(kb)
        answer_fn = lambda text, history: answer_from_concept(
            primary_adapter, kb, text, history)
        if args.checkpoint == "checkpoints/mcs_verbalizer.pt":
            args.checkpoint = "checkpoints/mcs_expanded_verbalizer.pt"
        if args.tokenizer == "checkpoints/mcs_verbalizer_tokenizer.json":
            args.tokenizer = "checkpoints/mcs_expanded_verbalizer_tokenizer.json"

    concept_adapter = compare_shadow = format_shadow = None
    if args.concept_shadow:
        # Compile from the same KB used by the answer engine, avoiding stale files.
        from concept import ConceptNetworkAdapter
        from concept.shadow import compare_answer, format_shadow_report
        concept_adapter = ConceptNetworkAdapter.from_kb(kb)
        compare_shadow = compare_answer
        format_shadow = format_shadow_report

    model = tokenizer = generate_fn = saved_cfg = device = None
    if not args.template_only:
        # Delayed import keeps the template-only baseline free of OpenMP issues.
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        import torch
        from chat import load_sft_model, generate_reply
        from model.tokenizer import CharTokenizer

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, tokenizer, saved_cfg = load_sft_model(
            args.checkpoint, args.tokenizer, device,
        )
        generate_fn = generate_reply

    def ask(user_text, history):
        result = answer_fn(user_text, history)
        canonical = result["canonical_answer"]
        if args.show_decision:
            print(f"答案类型：{result['status']}／{result['answer_type']}")
            print(f"标准答案：{canonical}")
        if concept_adapter is not None:
            shadow_report = compare_shadow(concept_adapter, result)
            print(format_shadow(shadow_report))

        if args.template_only:
            return canonical, history

        # In concept-primary mode, the answer engine alone owns discourse and
        # coreference. The verbalizer sees only this turn plus the canonical
        # answer, so earlier paraphrases cannot introduce entity drift.
        working_history = [] if args.concept_primary else list(history)
        current_messages = working_history + [{"role": "user", "content": user_text}]
        budget = saved_cfg["block_size"] - args.max_new_tokens

        # Drop oldest complete turns first, never the current answer facts.
        while len(working_history) >= 2:
            current_messages = working_history + [{"role": "user", "content": user_text}]
            token_count = len(tokenizer.encode(render_dialogue(current_messages, canonical)))
            if token_count <= budget:
                break
            working_history = working_history[2:]
        else:
            current_messages = [{"role": "user", "content": user_text}]

        if len(tokenizer.encode(render_dialogue(current_messages, canonical))) > budget:
            return canonical, history

        candidate = generate_fn(
            model,
            tokenizer,
            current_messages,
            block_size=saved_cfg["block_size"],
            device=device,
            knowledge_context=canonical,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        updated_history = history if args.concept_primary else working_history
        if verify_verbalization(result, candidate, kb):
            if args.show_decision:
                print("润色校验：通过")
            return candidate, updated_history

        if args.show_decision:
            print("润色校验：失败，已退回标准答案")
        return canonical, updated_history

    def run(user_text, history):
        answer, updated_history = ask(user_text, history)
        history.clear()
        history.extend(updated_history)
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": answer})
        return answer

    if args.prompt is not None:
        print("助手：" + run(args.prompt, []))
        return

    print("MCS 知识库定答与语言润色。输入 /reset 清空历史，输入 /exit 退出。")
    if concept_adapter is not None:
        print("概念网络实时影子：开启（只读核对，不替换最终回答）。")
    if args.concept_primary:
        print("概念网络主导回答：开启（小模型仅负责语言润色）。")
    history = []
    while True:
        try:
            user_text = input("用户：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text in ("/exit", "/quit"):
            break
        if user_text == "/reset":
            history = []
            print("对话历史已清空。")
            continue

        answer = run(user_text, history)
        print("助手：" + answer)
        max_messages = args.history_turns * 2
        if len(history) > max_messages:
            del history[:-max_messages]


if __name__ == "__main__":
    main()
