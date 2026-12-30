"""Concept-decided answers with optional short emotional reactions.

Examples:
    python emotion_verbalizer.py --prompt "老虎强壮吗？" --seed 7
    python emotion_verbalizer.py --prompt "你喜欢虫子吗？"
    python emotion_verbalizer.py --use-model --prompt "老虎强壮吗？" --emotion praise
    python emotion_verbalizer.py --template-only --prompt "小猫吃老鼠吗？" --emotion fear
"""

import argparse
import json
import os
from pathlib import Path
import random

from concept import ConceptNetworkAdapter
from concept.answerer import answer_question
from concept.emotion import (
    EMOTIONS, association_profile, auto_emotion, classify_stimulus,
    parse_preference_question, preference_response, reaction_text,
    render_emotion_context, verify_emotion, with_uncertainty_expression)


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", default=str(ROOT / "data" / "mcs_kb_expanded.json"))
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "mcs_emotion_verbalizer.pt"))
    parser.add_argument("--tokenizer", default=str(ROOT / "checkpoints" / "mcs_emotion_verbalizer_tokenizer.json"))
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--emotion", choices=("auto", *EMOTIONS), default="auto")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--use-model", action="store_true",
        help="可选：加载小模型润色普通事实回答；偏好回答仍由语调库生成")
    mode.add_argument(
        "--template-only", action="store_true",
        help="兼容旧命令：只使用语调库；现在这也是默认行为")
    parser.add_argument("--seed", type=int, default=None, help="随机语调与模拟偏好的可选随机种子")
    parser.add_argument("--show-decision", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    kb = json.loads(Path(args.kb).read_text(encoding="utf-8"))
    adapter = ConceptNetworkAdapter.from_kb(kb)
    rng = random.Random(args.seed)
    preference_emotions = {}
    model = tokenizer = config = device = None
    if args.use_model:
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        import torch
        from chat import generate_reply, load_sft_model
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, tokenizer, config = load_sft_model(
            args.checkpoint, args.tokenizer, device)

    def run(question, history):
        # Preference is an intention of its own, not a diet/relation question.
        # Keep the simulated stance stable within this session while varying
        # its wording. It is never learned into the concept network.
        entity = parse_preference_question(kb, question)
        if entity is not None:
            if entity not in preference_emotions:
                preference_emotions[entity] = (
                    rng.choice(("joy", "disgust"))
                    if args.emotion == "auto" else args.emotion
                )
            emotion = preference_emotions[entity]
            answer = preference_response(entity, kb, emotion, rng.randrange(20))
            if args.show_decision:
                print("意图：模拟偏好（不是知识库事实，也不代表真实情绪）")
                print(f"偏好反应：{EMOTIONS[emotion]}（本会话保持一致）")
                print(f"标准反应：{answer}")
            return answer

        result = answer_question(adapter, kb, question, history)
        profile = association_profile(adapter, result)
        expressive_result = with_uncertainty_expression(result, profile["level"])
        stimulus = classify_stimulus(result, kb)
        emotion = auto_emotion(stimulus) if args.emotion == "auto" else args.emotion
        intensity = "mild" if emotion == "neutral" else profile["intensity"]
        intensity_name = "平稳" if emotion == "neutral" else profile["intensity_name"]
        canonical = reaction_text(
            expressive_result, emotion, rng.randrange(20), intensity=intensity)
        render_profile = dict(profile, intensity_name=intensity_name)
        if args.show_decision:
            print(f"事实状态：{result['status']}／{result['answer_type']}")
            print(
                f"关联权重：{profile['weight']:.3f}；归一化：{profile['normalized']:.3f}；"
                f"关联{profile['level_name']}；语调{intensity_name}")
            print(f"权重依据：{profile['basis']}；不作为事实概率")
            print(f"刺激与反应：{stimulus}／{EMOTIONS[emotion]}")
            print(f"标准反应：{canonical}")
        if not args.use_model:
            return canonical
        candidate = generate_reply(
            model, tokenizer, [{"role": "user", "content": question}],
            block_size=config["block_size"], device=device,
            knowledge_context=render_emotion_context(
                expressive_result, emotion, stimulus, render_profile),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_k=args.top_k,
        )
        if verify_emotion(expressive_result, candidate, emotion, kb):
            if args.show_decision:
                print("情绪校验：通过")
            return candidate
        if args.show_decision:
            print("情绪校验：失败，已保留标准事实句和反应")
            print("模型候选：" + (candidate or "[空回答]"))
        return canonical

    if args.prompt is not None:
        print("助手：" + run(args.prompt, []))
        return
    print("可选反应：平静、喜悦、惊讶、恐惧、赞叹、厌恶。默认随机调用语调库，输入 /exit 退出。")
    history = []
    while True:
        try:
            question = input("用户：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question in ("/exit", "/quit"):
            break
        if not question:
            continue
        answer = run(question, history)
        print("助手：" + answer)
        history.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ])
        history = history[-8:]


if __name__ == "__main__":
    main()
