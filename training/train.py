"""
training/train.py

Trains both models on training/{train,validation}.json and saves
weights + vocab + label maps into ai/weights/, ready for
ai/classifier.py and ai/entity_extractor.py to load at inference time.

Run `python training/generate_data.py` first (or after any change to
config/commands.json / the stat registry / the templates).
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai.tokenizer import Vocab, LabelMap, tokenize  # noqa: E402
from ai.model import IntentClassifier, EntityTagger  # noqa: E402
from training.generate_data import TAG_SET, TEMPLATES  # noqa: E402

WEIGHTS_DIR = ROOT / "ai" / "weights"
TRAIN_DIR = ROOT / "training"
INTENT_SET = sorted(TEMPLATES.keys())


def load_split(name):
    return json.loads((TRAIN_DIR / f"{name}.json").read_text(encoding="utf-8"))


class IntentDataset(Dataset):
    def __init__(self, examples, vocab, label_map):
        self.examples = examples
        self.vocab = vocab
        self.label_map = label_map

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        ex = self.examples[i]
        ids = self.vocab.encode(ex["tokens"])
        return torch.tensor(ids), self.label_map.encode(ex["intent"])


class TagDataset(Dataset):
    def __init__(self, examples, vocab, tag_map):
        self.examples = examples
        self.vocab = vocab
        self.tag_map = tag_map

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        ex = self.examples[i]
        ids = self.vocab.encode(ex["tokens"])
        tags = [self.tag_map.encode(t) for t in ex["tags"]]
        return torch.tensor(ids), torch.tensor(tags)


def pad_collate_intent(batch):
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    padded = nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=0)
    return padded, lengths, torch.tensor(labels)


def pad_collate_tags(batch):
    seqs, tags = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    padded_seqs = nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=0)
    # pad tag sequences with -100 (ignored by CrossEntropyLoss)
    padded_tags = nn.utils.rnn.pad_sequence(tags, batch_first=True, padding_value=-100)
    return padded_seqs, lengths, padded_tags


def train_intent_classifier(train_ex, val_ex, vocab, epochs=25, batch_size=16, lr=1e-3, embed_dim=64, hidden_dim=64):
    label_map = LabelMap(INTENT_SET)
    train_ds = IntentDataset(train_ex, vocab, label_map)
    val_ds = IntentDataset(val_ex, vocab, label_map)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=pad_collate_intent)
    val_dl = DataLoader(val_ds, batch_size=batch_size, collate_fn=pad_collate_intent)

    model = IntentClassifier(len(vocab), len(INTENT_SET), embed_dim=embed_dim, hidden_dim=hidden_dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    # Track the best validation checkpoint rather than just keeping
    # whatever the model looks like after the final epoch -- on a small
    # dataset the model reliably overfits past a point (train loss keeps
    # dropping while val accuracy gets WORSE), so "last epoch" and "best
    # epoch" are not the same checkpoint.
    best_acc = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for ids, lengths, labels in train_dl:
            opt.zero_grad()
            logits = model(ids, lengths)
            loss = loss_fn(logits, labels)
            loss.backward()
            opt.step()
            total_loss += loss.item() * ids.size(0)

        acc = evaluate_intent(model, val_dl)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

        if epoch % 5 == 0 or epoch == epochs:
            print(f"[intent] epoch {epoch:2d}  loss={total_loss/len(train_ds):.4f}  val_acc={acc:.3f}")

    print(f"[intent] best checkpoint: epoch {best_epoch}  val_acc={best_acc:.3f}")
    model.load_state_dict(best_state)
    return model, label_map


@torch.no_grad()
def evaluate_intent(model, dl):
    model.eval()
    correct, total = 0, 0
    for ids, lengths, labels in dl:
        preds = model(ids, lengths).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total if total else 0.0


def train_entity_tagger(train_ex, val_ex, vocab, epochs=25, batch_size=16, lr=1e-3, embed_dim=64, hidden_dim=64):
    tag_map = LabelMap(TAG_SET)
    train_ds = TagDataset(train_ex, vocab, tag_map)
    val_ds = TagDataset(val_ex, vocab, tag_map)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=pad_collate_tags)
    val_dl = DataLoader(val_ds, batch_size=batch_size, collate_fn=pad_collate_tags)

    model = EntityTagger(len(vocab), len(TAG_SET), embed_dim=embed_dim, hidden_dim=hidden_dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    best_acc = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for ids, lengths, tags in train_dl:
            opt.zero_grad()
            logits = model(ids, lengths)  # (batch, seq, num_tags)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tags.reshape(-1))
            loss.backward()
            opt.step()
            total_loss += loss.item() * ids.size(0)

        acc = evaluate_tags(model, val_dl)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

        if epoch % 5 == 0 or epoch == epochs:
            print(f"[entity] epoch {epoch:2d}  loss={total_loss/len(train_ds):.4f}  val_token_acc={acc:.3f}")

    print(f"[entity] best checkpoint: epoch {best_epoch}  val_token_acc={best_acc:.3f}")
    model.load_state_dict(best_state)
    return model, tag_map


@torch.no_grad()
def evaluate_tags(model, dl):
    model.eval()
    correct, total = 0, 0
    for ids, lengths, tags in dl:
        preds = model(ids, lengths).argmax(dim=-1)
        mask = tags != -100
        correct += ((preds == tags) & mask).sum().item()
        total += mask.sum().item()
    return correct / total if total else 0.0


def main():
    train_ex = load_split("train")
    val_ex = load_split("validation")
    test_ex = load_split("test")  # template-level holdout -- see generate_data.py

    vocab = Vocab.build([ex["tokens"] for ex in train_ex])
    print(f"Vocab size: {len(vocab)}  train: {len(train_ex)}  val: {len(val_ex)}  test(unseen templates): {len(test_ex)}")

    intent_model, intent_labels = train_intent_classifier(train_ex, val_ex, vocab)
    tag_model, tag_labels = train_entity_tagger(train_ex, val_ex, vocab)

    test_intent_ds = IntentDataset(test_ex, vocab, intent_labels)
    test_intent_dl = DataLoader(test_intent_ds, batch_size=16, collate_fn=pad_collate_intent)
    test_intent_acc = evaluate_intent(intent_model, test_intent_dl)

    test_tag_ds = TagDataset(test_ex, vocab, tag_labels)
    test_tag_dl = DataLoader(test_tag_ds, batch_size=16, collate_fn=pad_collate_tags)
    test_tag_acc = evaluate_tags(tag_model, test_tag_dl)

    print()
    print("=== Honest generalization check (template-level holdout -- sentence structures never seen in training) ===")
    print(f"  intent accuracy:      {test_intent_acc:.3f}")
    print(f"  entity token accuracy: {test_tag_acc:.3f}")
    print("These are the numbers to trust, not the val_acc/val_token_acc above (that split shares")
    print("templates with train, so it measures memorization of phrasing more than generalization).")

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    vocab.save(WEIGHTS_DIR / "vocab.json")
    intent_labels.save(WEIGHTS_DIR / "intent_labels.json")
    tag_labels.save(WEIGHTS_DIR / "tag_labels.json")
    torch.save(intent_model.state_dict(), WEIGHTS_DIR / "intent_model.pth")
    torch.save(tag_model.state_dict(), WEIGHTS_DIR / "tag_model.pth")
    print(f"\nSaved weights + vocab + label maps to {WEIGHTS_DIR}")


if __name__ == "__main__":
    main()
