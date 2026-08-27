"""
ai/classifier.py

Loads the trained IntentClassifier weights and exposes a single
classify(text) -> (intent, confidence) function. This is the only
public surface other modules should use; nothing else here touches
raw tensors.
"""
from pathlib import Path

import torch
import torch.nn.functional as F

from .tokenizer import Vocab, LabelMap, tokenize
from .model import IntentClassifier

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


class IntentClassifierNotTrainedError(Exception):
    pass


class Classifier:
    def __init__(self, weights_dir=WEIGHTS_DIR):
        weights_dir = Path(weights_dir)
        vocab_path = weights_dir / "vocab.json"
        labels_path = weights_dir / "intent_labels.json"
        model_path = weights_dir / "intent_model.pth"

        if not (vocab_path.exists() and labels_path.exists() and model_path.exists()):
            raise IntentClassifierNotTrainedError(
                f"No trained intent model found in {weights_dir}. "
                f"Run training/generate_data.py then training/train.py first."
            )

        self.vocab = Vocab.load(vocab_path)
        self.labels = LabelMap.load(labels_path)
        self.model = IntentClassifier(len(self.vocab), len(self.labels.labels))
        self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.model.eval()

    @torch.no_grad()
    def classify(self, text: str):
        """Returns (intent: str, confidence: float, tokens: list[str])."""
        tokens = tokenize(text)
        if not tokens:
            return None, 0.0, tokens

        ids = torch.tensor([self.vocab.encode(tokens)])
        lengths = torch.tensor([len(tokens)])
        logits = self.model(ids, lengths)
        probs = F.softmax(logits, dim=1)[0]
        idx = int(probs.argmax())
        return self.labels.decode(idx), float(probs[idx]), tokens


_classifier = None


def get_classifier():
    global _classifier
    if _classifier is None:
        _classifier = Classifier()
    return _classifier


def classify(text: str):
    return get_classifier().classify(text)
