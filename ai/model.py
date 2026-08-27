"""
ai/model.py

Two small PyTorch models, trained from scratch on the templated data in
training/. There's no pretrained embedding source reachable from this
project's network allowlist, and the vocabulary here is small and
domain-specific anyway, so from-scratch embeddings are the right call,
not a limitation to work around later.

IntentClassifier: text -> one of commands.VALID_INTENTS
EntityTagger:      text -> per-token BIO tag (see training/generate_data.py
                    for the tag set)

Both share the same architecture shape (embed -> BiLSTM) since the task
is small; they're kept as separate modules/checkpoints rather than one
multi-task model so each can be retrained/evaluated independently, and
so a change to one (e.g. adding a new intent) doesn't require retraining
the other.
"""
import torch
import torch.nn as nn


class IntentClassifier(nn.Module):
    def __init__(self, vocab_size, num_intents, embed_dim=64, hidden_dim=64, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_dim * 2, num_intents)

    def forward(self, token_ids, lengths):
        # token_ids: (batch, seq_len)
        embedded = self.embedding(token_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)
        # h_n: (num_directions, batch, hidden_dim) -> concat fwd/bwd final states
        final = torch.cat([h_n[0], h_n[1]], dim=1)
        return self.fc(self.dropout(final))  # (batch, num_intents)


class EntityTagger(nn.Module):
    def __init__(self, vocab_size, num_tags, embed_dim=64, hidden_dim=64, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_dim * 2, num_tags)

    def forward(self, token_ids, lengths):
        embedded = self.embedding(token_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=token_ids.size(1)
        )
        return self.fc(self.dropout(out))  # (batch, seq_len, num_tags)
