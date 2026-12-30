"""
generate.py
===========
Generate Chinese text from a pretrained miniature LLM.

Run:
    python generate.py --prompt "虎" --max_new_tokens 30

Optional bilingual gloss (kept for later extension):
    python generate.py --prompt "虎" --show-english
"""

import argparse
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn.functional as F

from model.tokenizer import CharTokenizer
from model.mini_llm import MiniLLM
from model.glossary import gloss_text


def load_model(device, checkpoint_path="checkpoints/mini_llm.pt",
               tokenizer_path="checkpoints/tokenizer.json"):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    saved_cfg = checkpoint["config"]
    tokenizer = CharTokenizer.load(tokenizer_path)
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


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=50,
             temperature=0.3, top_k=10, block_size=128, device="cpu"):
    if prompt:
        idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    else:
        idx = torch.tensor([[tokenizer.bos_id]], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]

        # Pretraining never uses role or padding tokens. Prevent these
        # untrained embeddings from appearing as random visible output.
        for special in tokenizer.special_tokens:
            if special != "<eos>":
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
        idx = torch.cat([idx, next_id], dim=1)

    return tokenizer.decode(idx[0].tolist(), skip_special=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/mini_llm.pt")
    parser.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    parser.add_argument("--prompt", type=str, default="虎")
    parser.add_argument("--max_new_tokens", type=int, default=30)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--show-english", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, saved_cfg = load_model(
        device, args.checkpoint, args.tokenizer,
    )

    print(f"提示词：{args.prompt}")
    if args.show_english:
        print(f"英文 gloss：{gloss_text(args.prompt)}")
    print("-" * 60)

    for i in range(args.samples):
        output = generate(
            model, tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            block_size=saved_cfg["block_size"],
            device=device,
        )
        print(f"样本 {i + 1}：")
        print(f"  {output}")
        if args.show_english:
            print(f"  英文 gloss：{gloss_text(output)}")
        print("=" * 60)


if __name__ == "__main__":
    main()
