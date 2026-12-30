"""
model/tokenizer.py
==================
Character-level tokenizer with atomic dialogue tokens and explicit handling
of unknown characters.

The on-disk format remains compatible with the original character tokenizer.
"""

import json
import os


DEFAULT_SPECIAL_TOKENS = (
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<user>",
    "<assistant>",
    "<facts>",
)


class CharTokenizer:
    """A deterministic character tokenizer with atomic special tokens."""

    def __init__(
        self,
        text=None,
        texts=None,
        stoi=None,
        itos=None,
        special_tokens=None,
    ):
        self.special_tokens = list(special_tokens or DEFAULT_SPECIAL_TOKENS)
        if len(set(self.special_tokens)) != len(self.special_tokens):
            raise ValueError("特殊 token 不能重复")

        if stoi is not None and itos is not None:
            self.stoi = dict(stoi)
            self.itos = {int(k): v for k, v in itos.items()}
            self._validate_vocab()
            # Old files had no special tokens. Append them without changing
            # any existing token ID.
            for token in self.special_tokens:
                if token not in self.stoi:
                    new_id = len(self.stoi)
                    self.stoi[token] = new_id
                    self.itos[new_id] = token
        else:
            if texts is None:
                texts = [text] if text is not None else None
            if texts is None:
                raise ValueError("必须提供 text、texts 或 (stoi, itos)")

            observed = set()
            for sample in texts:
                for token, _ in self._scan(sample):
                    observed.add(token)
            ordinary = sorted(
                token for token in observed
                if token not in self.special_tokens
            )
            tokens = self.special_tokens + ordinary
            self.stoi = {token: i for i, token in enumerate(tokens)}
            self.itos = {i: token for token, i in self.stoi.items()}

        self.vocab_size = len(self.stoi)

    def _validate_vocab(self):
        if len(self.stoi) != len(self.itos):
            raise ValueError("stoi 与 itos 的大小不一致")
        for token, token_id in self.stoi.items():
            if self.itos.get(token_id) != token:
                raise ValueError(f"token 映射不一致：{token!r} -> {token_id}")
        expected = set(range(len(self.stoi)))
        if set(self.itos) != expected:
            raise ValueError("token ID 必须从 0 开始连续编号")

    def _scan(self, text):
        """Yield (token, character_offset), keeping special tokens atomic."""
        if not isinstance(text, str):
            raise TypeError("tokenizer 输入必须是字符串")
        specials = sorted(self.special_tokens, key=len, reverse=True)
        i = 0
        while i < len(text):
            for special in specials:
                if text.startswith(special, i):
                    yield special, i
                    i += len(special)
                    break
            else:
                yield text[i], i
                i += 1

    def __len__(self):
        return self.vocab_size

    @property
    def pad_id(self):
        return self.stoi["<pad>"]

    @property
    def unk_id(self):
        return self.stoi["<unk>"]

    @property
    def bos_id(self):
        return self.stoi["<bos>"]

    @property
    def eos_id(self):
        return self.stoi["<eos>"]

    def token_id(self, token):
        return self.stoi[token]

    def encode(self, text, strict=False, add_bos=False, add_eos=False):
        """Encode text; unknown characters become <unk> unless strict=True."""
        ids = [self.bos_id] if add_bos else []
        for token, offset in self._scan(text):
            token_id = self.stoi.get(token)
            if token_id is None:
                if strict:
                    raise ValueError(f"未知字符 {token!r}，字符偏移 {offset}")
                token_id = self.unk_id
            ids.append(token_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids, skip_special=False):
        tokens = []
        for token_id in ids:
            token_id = int(token_id)
            if token_id not in self.itos:
                raise ValueError(f"未知 token ID：{token_id}")
            token = self.itos[token_id]
            if skip_special and token in self.special_tokens:
                continue
            tokens.append(token)
        return "".join(tokens)

    def save(self, path):
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "format_version": 2,
                    "special_tokens": self.special_tokens,
                    "stoi": self.stoi,
                    "itos": {str(k): v for k, v in self.itos.items()},
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            stoi=data["stoi"],
            itos={int(k): v for k, v in data["itos"].items()},
            special_tokens=data.get("special_tokens", DEFAULT_SPECIAL_TOKENS),
        )
