"""
ai/tokenizer.py

Deliberately simple: the domain vocabulary is small and closed (player
names, competitions, stat words, common English question phrasing), so
a learned subword tokenizer would be overkill. Whitespace + basic
punctuation splitting, lowercased, with a vocab built from the training
set. Unknown words at inference time map to <unk> rather than crashing.
"""
import json
import re
from pathlib import Path

PAD, UNK = "<pad>", "<unk>"
_TOKEN_RE = re.compile(r"[a-z0-9]+|'")


def tokenize(text: str):
    """Lowercases and splits into word tokens (numbers kept as tokens,
    punctuation other than apostrophes dropped)."""
    return _TOKEN_RE.findall(text.lower())


class Vocab:
    def __init__(self, word2idx=None):
        self.word2idx = word2idx or {PAD: 0, UNK: 1}
        self.idx2word = {i: w for w, i in self.word2idx.items()}

    @classmethod
    def build(cls, list_of_token_lists, min_freq=1):
        freq = {}
        for tokens in list_of_token_lists:
            for t in tokens:
                freq[t] = freq.get(t, 0) + 1
        word2idx = {PAD: 0, UNK: 1}
        for word, count in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0])):
            if count >= min_freq and word not in word2idx:
                word2idx[word] = len(word2idx)
        return cls(word2idx)

    def encode(self, tokens, max_len=None):
        ids = [self.word2idx.get(t, self.word2idx[UNK]) for t in tokens]
        if max_len is not None:
            ids = ids[:max_len] + [self.word2idx[PAD]] * max(0, max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.word2idx)

    def save(self, path):
        Path(path).write_text(json.dumps(self.word2idx), encoding="utf-8")

    @classmethod
    def load(cls, path):
        word2idx = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(word2idx)


class LabelMap:
    """Bidirectional label <-> index mapping, used for both intents and
    BIO tags."""
    def __init__(self, labels):
        self.labels = list(labels)
        self.label2idx = {l: i for i, l in enumerate(self.labels)}

    def encode(self, label):
        return self.label2idx[label]

    def decode(self, idx):
        return self.labels[idx]

    def save(self, path):
        Path(path).write_text(json.dumps(self.labels), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
