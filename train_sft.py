"""
train_sft.py
============
Fine-tune a pretrained MiniLLM on multi-turn MCS dialogues.

Example:
    python train_sft.py

Smoke test:
    python train_sft.py --epochs 1 --max-steps-per-epoch 2 --eval-batches 2
"""

import argparse
from functools import partial
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import random
import time

import torch
from torch.utils.data import DataLoader

from config import Config
from data.dialogue_dataset import (
    IGNORE_INDEX,
    DialogueDataset,
    collate_dialogue_batch,
)
from model.mini_llm import MiniLLM
from model.tokenizer import CharTokenizer


def load_pretrained_model(path, tokenizer, device):
    checkpoint = torch.load(path, map_location=device)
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
    return model, saved_cfg


def supervised_count(labels):
    return int((labels != IGNORE_INDEX).sum().item())


@torch.no_grad()
def evaluate(model, loader, device, max_batches=0):
    model.eval()
    weighted_loss = 0.0
    token_count = 0
    for batch_index, batch in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        inputs = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        _, loss = model(inputs, labels)
        count = supervised_count(labels)
        if count == 0 or not torch.isfinite(loss):
            raise ValueError("验证批次没有有效监督 token，或损失不是有限值")
        weighted_loss += float(loss.detach()) * count
        token_count += count
    if token_count == 0:
        raise ValueError("验证集没有有效监督 token")
    model.train()
    return weighted_loss / token_count


def save_checkpoint(model, saved_cfg, tokenizer, output, tokenizer_output, metadata):
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "config": saved_cfg,
        "training": metadata,
    }, output)
    tokenizer.save(tokenizer_output)


def main():
    defaults = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrain", default="checkpoints/mini_llm.pt")
    parser.add_argument(
        "--from-scratch", action="store_true",
        help="从随机初始化开始训练，适用于独立扩展词表；不读取预训练检查点",
    )
    parser.add_argument("--block-size", type=int, default=None,
                        help="从头训练时覆盖上下文长度")
    parser.add_argument("--tokenizer", default=defaults.tokenizer_path)
    parser.add_argument("--train-data", default=defaults.dialogue_train_path)
    parser.add_argument("--validation-data", default=defaults.dialogue_validation_path)
    parser.add_argument(
        "--grounded",
        action="store_true",
        help="使用带 <facts> 的知识库增强数据，并写入独立检查点",
    )
    parser.add_argument(
        "--stage",
        choices=("sft", "verbalizer"),
        default="sft",
        help="训练阶段标记，写入检查点元数据",
    )
    parser.add_argument("--output", default="checkpoints/mcs_sft.pt")
    parser.add_argument("--tokenizer-output", default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-delta", type=float, default=1e-3)
    parser.add_argument("--max-length", type=int, default=0, help="0 表示沿用预训练上下文")
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default=defaults.device)
    args = parser.parse_args()

    if args.grounded:
        if args.train_data == defaults.dialogue_train_path:
            args.train_data = defaults.dialogue_grounded_train_path
        if args.validation_data == defaults.dialogue_validation_path:
            args.validation_data = defaults.dialogue_grounded_validation_path
        if args.output == "checkpoints/mcs_sft.pt":
            args.output = "checkpoints/mcs_sft_grounded.pt"

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device
    tokenizer = CharTokenizer.load(args.tokenizer)
    if args.from_scratch:
        saved_cfg = {
            "n_embd": defaults.n_embd,
            "n_head": defaults.n_head,
            "n_layer": defaults.n_layer,
            "block_size": args.block_size or defaults.block_size,
            "dropout": defaults.dropout,
        }
        model = MiniLLM(vocab_size=tokenizer.vocab_size, **saved_cfg).to(device)
    else:
        if args.block_size is not None:
            raise ValueError("--block-size 只能与 --from-scratch 一起使用")
        model, saved_cfg = load_pretrained_model(args.pretrain, tokenizer, device)
    max_length = args.max_length or saved_cfg["block_size"]
    if max_length > saved_cfg["block_size"]:
        raise ValueError("SFT max_length 不能超过预训练模型的 block_size")

    train_set = DialogueDataset(args.train_data, tokenizer, max_length)
    validation_set = DialogueDataset(args.validation_data, tokenizer, max_length)
    collate = partial(collate_dialogue_batch, pad_id=tokenizer.pad_id)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    print(f"Device: {device}")
    print(f"Mode: {args.stage}{' / knowledge-grounded' if args.grounded else ''}")
    print(f"Parameters: {model.num_params():,}")
    print(f"Train dialogues: {len(train_set)}")
    print(f"Validation dialogues: {len(validation_set)}")
    print(f"Supervised training tokens: {train_set.supervised_tokens:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    tokenizer_output = args.tokenizer_output or (
        os.path.splitext(args.output)[0] + "_tokenizer.json"
    )

    best_val = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    start = time.time()

    for epoch in range(args.epochs):
        model.train()
        weighted_loss = 0.0
        token_count = 0
        for step, batch in enumerate(train_loader):
            if args.max_steps_per_epoch and step >= args.max_steps_per_epoch:
                break
            inputs = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            _, loss = model(inputs, labels)
            count = supervised_count(labels)
            if count == 0 or not torch.isfinite(loss):
                raise ValueError("训练批次没有有效监督 token，或损失不是有限值")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            weighted_loss += float(loss.detach()) * count
            token_count += count

        train_loss = weighted_loss / token_count
        val_loss = evaluate(model, validation_loader, device, args.eval_batches)
        improved = val_loss < best_val - args.min_delta
        if improved:
            best_val = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                model, saved_cfg, tokenizer, args.output, tokenizer_output,
                {
                    "stage": args.stage,
                    "grounded": args.grounded,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val,
                    "pretrain_checkpoint": (
                        None if args.from_scratch else os.path.abspath(args.pretrain)),
                    "from_scratch": args.from_scratch,
                    "learning_rate": args.learning_rate,
                    "seed": args.seed,
                },
            )
        else:
            epochs_without_improvement += 1

        print(
            f"epoch {epoch:02d} | train {train_loss:.4f} | "
            f"val {val_loss:.4f} | {time.time()-start:.1f}s"
            + (" | saved best" if improved else "")
        )
        if epochs_without_improvement >= args.patience:
            print(
                f"Early stopping: validation loss did not improve for "
                f"{args.patience} epochs."
            )
            break

    print(
        f"Saved best SFT checkpoint to {args.output} "
        f"(epoch={best_epoch}, val_loss={best_val:.4f})"
    )
    print(f"Tokenizer: {tokenizer_output}")


if __name__ == "__main__":
    main()
