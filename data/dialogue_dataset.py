"""
data/dialogue_dataset.py
========================
PyTorch dataset for multi-turn SFT. Only selected assistant content and its
terminating <eos> are supervised. Grounded turn examples supervise only the
last assistant answer; facts, user text, roles, and padding are masked.
"""

import json

import torch
from torch.utils.data import Dataset


IGNORE_INDEX = -100


def read_dialogue_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number} 不是有效 JSON") from exc
    return records


def encode_dialogue(record, tokenizer, max_length=512):
    """Create a flat LM sequence with assistant-only next-token labels."""
    input_ids = [tokenizer.bos_id]
    labels = [IGNORE_INDEX]

    # Retrieved knowledge is context, never a generation target.
    knowledge_context = record.get("knowledge_context", "")
    if knowledge_context:
        context_ids = tokenizer.encode(knowledge_context, strict=True)
        input_ids.append(tokenizer.token_id("<facts>"))
        labels.append(IGNORE_INDEX)
        input_ids.extend(context_ids)
        labels.extend([IGNORE_INDEX] * len(context_ids))
        input_ids.append(tokenizer.eos_id)
        labels.append(IGNORE_INDEX)

    supervise_last_only = record.get("supervise_last_assistant_only", False)
    for message_index, message in enumerate(record["messages"]):
        role = message["role"]
        if role not in ("user", "assistant"):
            raise ValueError(f"不支持的角色：{role}")
        role_id = tokenizer.token_id(f"<{role}>")
        content_ids = tokenizer.encode(message["content"], strict=True)
        supervise = role == "assistant" and (
            not supervise_last_only or message_index == len(record["messages"]) - 1
        )

        input_ids.append(role_id)
        labels.append(IGNORE_INDEX)
        input_ids.extend(content_ids)
        if supervise:
            labels.extend(content_ids)
        else:
            labels.extend([IGNORE_INDEX] * len(content_ids))

        input_ids.append(tokenizer.eos_id)
        labels.append(tokenizer.eos_id if supervise else IGNORE_INDEX)

    # MiniLLM does not shift labels internally. Remove the final input and the
    # first target so labels[t] is always the next token for input_ids[t].
    if len(input_ids) - 1 > max_length:
        raise ValueError(
            f"对话 {record.get('dialogue_id', '<unknown>')} 的模型输入长度为 "
            f"{len(input_ids) - 1}，超过 max_length={max_length}"
        )
    return input_ids[:-1], labels[1:]


class DialogueDataset(Dataset):
    """Pre-tokenized dialogue records, returned without padding."""

    def __init__(self, path, tokenizer, max_length=512):
        self.path = path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.records = read_dialogue_jsonl(path)
        if not self.records:
            raise ValueError(f"对话数据为空：{path}")
        self.examples = [
            encode_dialogue(record, tokenizer, max_length) for record in self.records
        ]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        input_ids, labels = self.examples[index]
        record = self.records[index]
        return {
            "input_ids": input_ids,
            "labels": labels,
            "dialogue_id": record.get("dialogue_id", str(index)),
            "template_group": record["template_group"],
        }

    @property
    def supervised_tokens(self):
        return sum(
            sum(label != IGNORE_INDEX for label in labels)
            for _, labels in self.examples
        )


def collate_dialogue_batch(batch, pad_id):
    """Right-pad a batch; real tokens therefore never attend to later padding."""
    if not batch:
        raise ValueError("空 batch")
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids, labels, attention_mask = [], [], []

    for item in batch:
        ids = item["input_ids"]
        target = item["labels"]
        padding = max_len - len(ids)
        input_ids.append(ids + [pad_id] * padding)
        labels.append(target + [IGNORE_INDEX] * padding)
        attention_mask.append([1] * len(ids) + [0] * padding)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "dialogue_ids": [item["dialogue_id"] for item in batch],
        "template_groups": [item["template_group"] for item in batch],
    }
