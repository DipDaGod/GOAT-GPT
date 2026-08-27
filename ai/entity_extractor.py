"""
ai/entity_extractor.py

Loads the trained EntityTagger weights and exposes extract(text) ->
list of {"type", "text", "start", "end"} spans.

This module's job stops at "find spans and label their type," plus two
narrow bits of canonicalization the downstream commands.py layer can't
do on its own:
  - STAT spans: natural phrases ("shots on target") get mapped to the
    exact calculations.STAT_REGISTRY key ("shotsOnTarget") using the
    lexicon built by training/generate_data.py, since commands.normalize_stat
    only reliably matches exact keys or underscore-style phrases, not
    arbitrary camelCase-vs-spaced-words variants.
  - COUNT spans: word forms ("last five") get mapped to a digit string.

PLAYER / OPPONENT / COMPETITION / SEASON / ROUND spans are left as raw
recognized text -- commands.py already owns alias resolution for those
(PLAYER_ALIASES, OPPONENT_TEAM_ALIASES, config/commands.json) and is
the single source of truth for it. Extractor doesn't second-guess it.
"""
from pathlib import Path
import json

import torch

from .tokenizer import Vocab, LabelMap, tokenize
from .model import EntityTagger

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


class EntityExtractorNotTrainedError(Exception):
    pass


def _bio_to_spans(tokens, tag_labels):
    """Decodes a BIO tag sequence into contiguous typed spans."""
    spans = []
    current_type = None
    current_tokens = []
    current_start = None

    def flush():
        if current_type is not None:
            # SEASON values are numeric ("2019", "2020") because the
            # tokenizer strips the hyphen out of "2019-2020" -- rejoin
            # with "-" instead of a space so commands.normalize_season's
            # "YYYY-YYYY" / "YY-YY" parser (which expects the hyphen
            # back) can actually match it. Any non-digit token in the
            # span (shouldn't happen for SEASON, but don't guess if it
            # does) falls back to a plain space join.
            if current_type == "SEASON" and all(t.isdigit() for t in current_tokens):
                text = "-".join(current_tokens)
            else:
                text = " ".join(current_tokens)
            spans.append({
                "type": current_type,
                "text": text,
                "start": current_start,
                "end": current_start + len(current_tokens),
            })

    for i, (tok, tag) in enumerate(zip(tokens, tag_labels)):
        if tag.startswith("B-"):
            flush()
            current_type = tag[2:]
            current_tokens = [tok]
            current_start = i
        elif tag.startswith("I-") and current_type == tag[2:]:
            current_tokens.append(tok)
        else:
            # O, or an I- with no matching B- (malformed prediction) --
            # treat as a boundary rather than silently merging into the
            # wrong span.
            flush()
            current_type = None
            current_tokens = []
            current_start = None
    flush()
    return spans


class EntityExtractor:
    def __init__(self, weights_dir=WEIGHTS_DIR):
        weights_dir = Path(weights_dir)
        vocab_path = weights_dir / "vocab.json"
        labels_path = weights_dir / "tag_labels.json"
        model_path = weights_dir / "tag_model.pth"
        lexicon_path = weights_dir / "entity_lexicon.json"

        if not (vocab_path.exists() and labels_path.exists() and model_path.exists()):
            raise EntityExtractorNotTrainedError(
                f"No trained entity model found in {weights_dir}. "
                f"Run training/generate_data.py then training/train.py first."
            )

        self.vocab = Vocab.load(vocab_path)
        self.tags = LabelMap.load(labels_path)
        self.model = EntityTagger(len(self.vocab), len(self.tags.labels))
        self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.model.eval()

        self.lexicon = {"stat_phrase_to_key": {}, "count_words_to_digits": {}}
        if lexicon_path.exists():
            self.lexicon = json.loads(lexicon_path.read_text(encoding="utf-8"))

    @torch.no_grad()
    def extract(self, text: str):
        tokens = tokenize(text)
        if not tokens:
            return []

        ids = torch.tensor([self.vocab.encode(tokens)])
        lengths = torch.tensor([len(tokens)])
        logits = self.model(ids, lengths)[0]  # (seq_len, num_tags)
        pred_ids = logits.argmax(dim=-1).tolist()[: len(tokens)]
        tag_labels = [self.tags.decode(i) for i in pred_ids]

        spans = _bio_to_spans(tokens, tag_labels)

        for span in spans:
            if span["type"] == "STAT":
                canonical = self.lexicon["stat_phrase_to_key"].get(span["text"])
                if canonical:
                    span["canonical"] = canonical
            elif span["type"] == "COUNT":
                digits = self.lexicon["count_words_to_digits"].get(span["text"])
                if digits is None and span["text"].isdigit():
                    digits = span["text"]
                if digits:
                    span["canonical"] = digits

        return spans


_extractor = None


def get_extractor():
    global _extractor
    if _extractor is None:
        _extractor = EntityExtractor()
    return _extractor


def extract(text: str):
    return get_extractor().extract(text)
