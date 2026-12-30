"""
chat.py
=======
Run Chinese multi-turn dialogue with an SFT MiniLLM checkpoint.

End-to-end baseline:
    python chat.py

Knowledge-grounded model:
    python chat.py --grounded

Single-turn grounded test:
    python chat.py --grounded --prompt "老虎吃什么？" --show-facts

Interactive commands: /reset clears history; /exit or /quit exits.
"""

import argparse
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn.functional as F

from data.build_corpus import load_knowledge_base
from data.knowledge import build_knowledge_context, retrieve_knowledge
from model.mini_llm import MiniLLM
from model.tokenizer import CharTokenizer


def load_sft_model(checkpoint_path, tokenizer_path, device):
    tokenizer = CharTokenizer.load(tokenizer_path)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    saved_cfg = checkpoint["config"]
    model = MiniLLM(
        vocab_size=tokenizer.vocab_size,
        n_embd=saved_cfg["n_embd"],
        n_head=saved_cfg["n_head"],
        n_layer=saved_cfg["n_layer"],
        block_size=saved_cfg["block_size"],
        dropout=saved_cfg["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, tokenizer, saved_cfg


def build_prompt(history, knowledge_context=None):
    parts = ["<bos>"]
    if knowledge_context:
        parts.extend(("<facts>", knowledge_context, "<eos>"))
    for message in history:
        role = message["role"]
        parts.extend((f"<{role}>", message["content"], "<eos>"))
    parts.append("<assistant>")
    return "".join(parts)


@torch.no_grad()
def generate_reply(
    model,
    tokenizer,
    history,
    block_size,
    device,
    knowledge_context=None,
    max_new_tokens=60,
    temperature=0.2,
    top_k=5,
):
    prompt = build_prompt(history, knowledge_context)
    ids = tokenizer.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    generated = []

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]

        # The model must not start a new role or emit padding on its own.
        for special in ("<pad>", "<bos>", "<user>", "<assistant>", "<facts>"):
            logits[:, tokenizer.token_id(special)] = float("-inf")

        if temperature <= 0:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

        token_id = int(next_id.item())
        if token_id == tokenizer.eos_id:
            break
        generated.append(token_id)
        idx = torch.cat([idx, next_id], dim=1)

    return tokenizer.decode(generated, skip_special=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grounded", action="store_true", help="启用知识库检索与事实注入")
    parser.add_argument("--kb", default="data/mcs_kb.json")
    parser.add_argument("--checkpoint", default="checkpoints/mcs_sft.pt")
    parser.add_argument("--tokenizer", default="checkpoints/mcs_sft_tokenizer.json")
    parser.add_argument("--prompt", default=None, help="提供后只回答一次，不进入交互")
    parser.add_argument("--show-facts", action="store_true", help="显示本轮检索到的事实")
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--history-turns", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.grounded:
        if args.checkpoint == "checkpoints/mcs_sft.pt":
            args.checkpoint = "checkpoints/mcs_sft_grounded.pt"
        if args.tokenizer == "checkpoints/mcs_sft_tokenizer.json":
            args.tokenizer = "checkpoints/mcs_sft_grounded_tokenizer.json"

    model, tokenizer, saved_cfg = load_sft_model(
        args.checkpoint, args.tokenizer, args.device,
    )
    kb = load_knowledge_base(args.kb) if args.grounded else None

    def ask(user_text, history):
        history.append({"role": "user", "content": user_text})
        knowledge_context = None
        if args.grounded:
            facts = retrieve_knowledge(kb, user_text, history)
            knowledge_context = build_knowledge_context(facts, kb)
            if args.show_facts:
                print("检索事实：\n" + knowledge_context)
        answer = generate_reply(
            model,
            tokenizer,
            history,
            block_size=saved_cfg["block_size"],
            device=args.device,
            knowledge_context=knowledge_context,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        history.append({"role": "assistant", "content": answer})
        return answer

    if args.prompt is not None:
        print("助手：" + ask(args.prompt, []))
        return

    print("MCS 小动物对话模型。输入 /reset 清空历史，输入 /exit 退出。")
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

        answer = ask(user_text, history)
        print("助手：" + (answer or "[空回答]"))
        max_messages = args.history_turns * 2
        if len(history) > max_messages:
            history = history[-max_messages:]


if __name__ == "__main__":
    main()
