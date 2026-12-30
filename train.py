"""
train.py
========
Pretrain the miniature LLM and save the best validation checkpoint.

Run:
    python train.py
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import math
import time

import torch

from config import Config
from model.tokenizer import CharTokenizer
from model.mini_llm import MiniLLM


CHECKPOINT_PATH = "checkpoints/mini_llm.pt"
TOKENIZER_OUTPUT_PATH = "checkpoints/tokenizer.json"


def prepare_data(text, tokenizer, block_size, split=0.9):
    data = torch.tensor(tokenizer.encode(text, strict=True), dtype=torch.long)
    if len(data) < 4:
        raise ValueError("预训练数据太短，无法构造训练与验证序列")
    n = int(len(data) * split)
    return data[:n], data[n:]


def get_lr(it, cfg):
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / cfg.warmup_iters
    if it > cfg.max_iters:
        return cfg.learning_rate * 0.1
    ratio = (it - cfg.warmup_iters) / (cfg.max_iters - cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return cfg.learning_rate * 0.1 + coeff * (
        cfg.learning_rate - cfg.learning_rate * 0.1
    )


def make_get_batch(cfg):
    def get_batch(data):
        # Short learning-curve subsets use shorter windows; the model can
        # process any length up to its configured block_size.
        if len(data) < 3:
            raise ValueError("序列至少需要三个 token 才能构造下一 token 样本")
        block_size = min(cfg.block_size, len(data) - 2)
        ix = torch.randint(len(data) - block_size - 1, (cfg.batch_size,))
        x = torch.stack([data[i:i + block_size] for i in ix])
        y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
        return x, y
    return get_batch


@torch.no_grad()
def estimate_loss(model, get_batch, train_data, val_data, cfg):
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = get_batch(data)
            x, y = x.to(cfg.device), y.to(cfg.device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def save_pretrain_checkpoint(model, cfg, tokenizer, best_iter, best_val):
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "config": cfg.to_dict(),
        "training": {
            "stage": "pretrain",
            "best_iter": best_iter,
            "best_val_loss": best_val,
        },
    }, CHECKPOINT_PATH)
    tokenizer.save(TOKENIZER_OUTPUT_PATH)


def main():
    cfg = Config()
    torch.manual_seed(cfg.seed)

    if not os.path.exists(cfg.data_path):
        raise FileNotFoundError(
            f"Pretraining corpus not found at {cfg.data_path}. "
            "Run 'python data/build_pretrain.py' first."
        )
    if not os.path.exists(cfg.tokenizer_path):
        raise FileNotFoundError(
            f"Shared tokenizer not found at {cfg.tokenizer_path}. Run "
            "'python data/build_pretrain.py', 'python data/build_dialogues.py', "
            "and 'python data/build_tokenizer.py' first."
        )
    with open(cfg.data_path, "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer.load(cfg.tokenizer_path)
    train_data, val_data = prepare_data(text, tokenizer, cfg.block_size)
    get_batch = make_get_batch(cfg)

    model = MiniLLM(
        vocab_size=tokenizer.vocab_size,
        n_embd=cfg.n_embd,
        n_head=cfg.n_head,
        n_layer=cfg.n_layer,
        block_size=cfg.block_size,
        dropout=cfg.dropout,
    ).to(cfg.device)

    print(f"Device: {cfg.device}")
    print(f"Parameters: {model.num_params():,}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Training tokens: {len(train_data):,}")
    print("-" * 50)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay, betas=(0.9, 0.95),
    )

    start = time.time()
    best_val = float("inf")
    best_iter = -1
    evaluations_without_improvement = 0

    for it in range(cfg.max_iters):
        lr = get_lr(it, cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        should_stop = False
        if it % cfg.eval_interval == 0 or it == cfg.max_iters - 1:
            losses = estimate_loss(model, get_batch, train_data, val_data, cfg)
            improved = losses["val"] < best_val - cfg.min_delta
            if improved:
                best_val = losses["val"]
                best_iter = it
                evaluations_without_improvement = 0
                save_pretrain_checkpoint(model, cfg, tokenizer, best_iter, best_val)
            else:
                evaluations_without_improvement += 1

            print(
                f"iter {it:4d} | train {losses['train']:.4f} | "
                f"val {losses['val']:.4f} | "
                f"ppl {math.exp(losses['val']):.2f} | "
                f"lr {lr:.2e} | {time.time()-start:.0f}s"
                + (" | saved best" if improved else "")
            )
            if evaluations_without_improvement >= cfg.early_stopping_patience:
                print(
                    f"Early stopping: validation loss did not improve for "
                    f"{cfg.early_stopping_patience} evaluations."
                )
                should_stop = True

        if should_stop:
            break

        x, y = get_batch(train_data)
        x, y = x.to(cfg.device), y.to(cfg.device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

    print(
        f"Saved best pretraining checkpoint to {CHECKPOINT_PATH} "
        f"(iter={best_iter}, val_loss={best_val:.4f})"
    )


if __name__ == "__main__":
    main()
