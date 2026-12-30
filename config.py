"""
config.py
=========
Central configuration for the miniature LLM.
"""

from dataclasses import dataclass, asdict


@dataclass
class Config:
    # Data
    data_path: str = "data/pretrain.txt"
    tokenizer_path: str = "data/tokenizer.json"
    dialogue_train_path: str = "data/dialogue_train.jsonl"
    dialogue_validation_path: str = "data/dialogue_validation.jsonl"
    dialogue_test_path: str = "data/dialogue_test.jsonl"
    dialogue_grounded_train_path: str = "data/dialogue_grounded_train.jsonl"
    dialogue_grounded_validation_path: str = "data/dialogue_grounded_validation.jsonl"
    dialogue_grounded_test_path: str = "data/dialogue_grounded_test.jsonl"
    block_size: int = 128

    # Model
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1

    # Pretraining
    batch_size: int = 8
    learning_rate: float = 3e-4
    max_iters: int = 500
    eval_interval: int = 20
    eval_iters: int = 20
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_iters: int = 100
    early_stopping_patience: int = 5
    min_delta: float = 1e-3

    # Generation
    temperature: float = 0.3
    top_k: int = 10

    # System
    device: str = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    seed: int = 1337

    def to_dict(self):
        return asdict(self)
