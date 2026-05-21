# scripts/translators/seq2seq.py
# =============================================================================
# BACKEND 3 – CHARACTER-LEVEL SEQ2SEQ (LSTM ENCODER-DECODER)
# =============================================================================
# Strategy: train a classic encoder-decoder with attention on the parallel
# corpus.  Works at the *character* level so it can generalise to unseen words.
#
# Architecture:
#   Encoder  – Embedding → LSTM → context vector
#   Decoder  – Embedding → LSTM (conditioned on context) → Linear → softmax
#
# Pros  : actually learns to generate new translations, not just retrieve
# Cons  : needs PyTorch; with 20 sentences the model memorises rather than
#         generalises – more data = better performance

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import random
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from base_translator import BaseTranslator
from data_loader import get_pairs, train_test_split
from config import SEQ2SEQ, MODELS_DIR

# ── Special tokens ──────────────────────────────────────────────────────────
PAD = "<pad>"
SOS = "<sos>"   # start-of-sequence
EOS = "<eos>"   # end-of-sequence
UNK = "<unk>"   # unknown character


# ===========================================================================
# Vocabulary helper
# ===========================================================================

class Vocab:
    """Maps characters ↔ integer indices."""

    def __init__(self):
        self.char2idx: dict[str, int] = {PAD: 0, SOS: 1, EOS: 2, UNK: 3}
        self.idx2char: dict[int, str] = {v: k for k, v in self.char2idx.items()}

    def build(self, sentences: list[str]) -> None:
        for sentence in sentences:
            for ch in sentence:
                if ch not in self.char2idx:
                    idx = len(self.char2idx)
                    self.char2idx[ch] = idx
                    self.idx2char[idx] = ch

    def encode(self, sentence: str, add_eos: bool = True) -> list[int]:
        ids = [self.char2idx.get(ch, self.char2idx[UNK]) for ch in sentence]
        if add_eos:
            ids.append(self.char2idx[EOS])
        return ids

    def decode(self, ids: list[int]) -> str:
        chars = []
        for i in ids:
            ch = self.idx2char.get(i, UNK)
            if ch == EOS:
                break
            if ch not in (PAD, SOS, UNK):
                chars.append(ch)
        return "".join(chars)

    def __len__(self) -> int:
        return len(self.char2idx)


# ===========================================================================
# Encoder
# ===========================================================================

class Encoder(nn.Module):
    """
    LSTM encoder.

    Input  : (seq_len, batch) token indices
    Output : final hidden & cell state  →  (num_layers, batch, hidden_dim)
    """

    def __init__(self, vocab_size: int, embed_dim: int,
                 hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers,
                            dropout=dropout if num_layers > 1 else 0,
                            batch_first=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        # src: (seq_len, batch)
        embedded = self.dropout(self.embedding(src))   # (seq_len, batch, embed)
        _, (hidden, cell) = self.lstm(embedded)
        return hidden, cell


# ===========================================================================
# Decoder
# ===========================================================================

class Decoder(nn.Module):
    """
    LSTM decoder with teacher forcing support.

    At each step the decoder takes one character, produces a distribution over
    the target vocabulary, and emits the next character.
    """

    def __init__(self, vocab_size: int, embed_dim: int,
                 hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm       = nn.LSTM(embed_dim, hidden_dim, num_layers,
                                  dropout=dropout if num_layers > 1 else 0,
                                  batch_first=False)
        self.fc_out    = nn.Linear(hidden_dim, vocab_size)
        self.dropout   = nn.Dropout(dropout)

    def forward(self, token, hidden, cell):
        # token : (batch,)  →  unsqueeze to (1, batch)
        token    = token.unsqueeze(0)
        embedded = self.dropout(self.embedding(token))        # (1, batch, embed)
        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        prediction = self.fc_out(output.squeeze(0))           # (batch, vocab)
        return prediction, hidden, cell


# ===========================================================================
# Seq2Seq wrapper
# ===========================================================================

class Seq2SeqModel(nn.Module):
    def __init__(self, encoder, decoder, sos_idx, eos_idx, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.sos_idx = sos_idx
        self.eos_idx = eos_idx
        self.device  = device

    def forward(self, src, trg, teacher_forcing_ratio: float = 0.5):
        """
        src : (src_len, batch)
        trg : (trg_len, batch)  ← includes leading <sos>
        Returns logits: (trg_len-1, batch, vocab_size)
        """
        batch_size = src.shape[1]
        trg_len    = trg.shape[0]
        vocab_size = self.decoder.vocab_size

        outputs = torch.zeros(trg_len, batch_size, vocab_size).to(self.device)
        hidden, cell = self.encoder(src)

        # First decoder input is <sos>
        dec_input = trg[0]

        for t in range(1, trg_len):
            output, hidden, cell = self.decoder(dec_input, hidden, cell)
            outputs[t] = output
            teacher_force = random.random() < teacher_forcing_ratio
            top1     = output.argmax(dim=1)
            dec_input = trg[t] if teacher_force else top1

        return outputs


# ===========================================================================
# Seq2Seq Translator (BaseTranslator subclass)
# ===========================================================================

class Seq2SeqTranslator(BaseTranslator):
    """
    Character-level LSTM seq2seq translation backend.

    Call fit() to train, then translate() to infer.
    Trained weights are saved to models/seq2seq.pt and reloaded automatically.
    """

    @property
    def name(self) -> str:
        return "Seq2Seq LSTM"

    def __init__(self):
        cfg    = SEQ2SEQ
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.src_vocab = Vocab()
        self.trg_vocab = Vocab()

        self.cfg     = cfg
        self.model   = None
        self._trained = False

        # Try loading a pre-trained model if one exists
        save_path = Path(cfg["model_save_path"])
        if save_path.exists():
            self._load(save_path)

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------

    def _prepare_pairs(self, pairs: list[dict]):
        """Encode pairs into tensors."""
        data = []
        for p in pairs:
            src_ids = self.src_vocab.encode(p["hokkien"].lower())
            trg_ids = ([self.trg_vocab.char2idx[SOS]]
                       + self.trg_vocab.encode(p["indonesian"].lower()))
            data.append((src_ids, trg_ids))
        return data

    @staticmethod
    def _pad_batch(sequences: list[list[int]], pad_idx: int = 0):
        max_len = max(len(s) for s in sequences)
        padded  = [s + [pad_idx] * (max_len - len(s)) for s in sequences]
        return torch.tensor(padded).T  # (seq_len, batch)

    # ------------------------------------------------------------------
    # Build model
    # ------------------------------------------------------------------

    def _build_model(self):
        cfg = self.cfg
        encoder = Encoder(len(self.src_vocab), cfg["embedding_dim"],
                          cfg["hidden_dim"], cfg["num_layers"], cfg["dropout"])
        decoder = Decoder(len(self.trg_vocab), cfg["embedding_dim"],
                          cfg["hidden_dim"], cfg["num_layers"], cfg["dropout"])
        model = Seq2SeqModel(
            encoder, decoder,
            sos_idx=self.trg_vocab.char2idx[SOS],
            eos_idx=self.trg_vocab.char2idx[EOS],
            device=self.device,
        ).to(self.device)
        return model

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, pairs: list[dict]) -> None:
        """Train the encoder-decoder on the given sentence pairs."""
        cfg = self.cfg

        # Build vocabularies
        self.src_vocab.build([p["hokkien"].lower()  for p in pairs])
        self.trg_vocab.build([p["indonesian"].lower() for p in pairs])

        self.model = self._build_model()
        optimizer  = optim.Adam(self.model.parameters(), lr=cfg["learning_rate"])
        criterion  = nn.CrossEntropyLoss(ignore_index=0)

        encoded_data = self._prepare_pairs(pairs)

        print(f"\n[Seq2Seq] Training on {len(pairs)} pairs for {cfg['epochs']} epochs …")
        for epoch in range(1, cfg["epochs"] + 1):
            self.model.train()
            epoch_loss = 0.0

            # Mini-batch loop
            random.shuffle(encoded_data)
            for i in range(0, len(encoded_data), cfg["batch_size"]):
                batch  = encoded_data[i : i + cfg["batch_size"]]
                src_b  = self._pad_batch([b[0] for b in batch]).to(self.device)
                trg_b  = self._pad_batch([b[1] for b in batch]).to(self.device)

                optimizer.zero_grad()
                output = self.model(src_b, trg_b, cfg["teacher_forcing_ratio"])

                # output: (trg_len, batch, vocab) – skip <sos> at position 0
                out_flat = output[1:].reshape(-1, len(self.trg_vocab))
                trg_flat = trg_b[1:].reshape(-1)
                loss = criterion(out_flat, trg_flat)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()

            if epoch % 50 == 0 or epoch == 1:
                avg = epoch_loss / math.ceil(len(encoded_data) / cfg["batch_size"])
                print(f"  Epoch {epoch:3d} | loss = {avg:.4f}")

        self._trained = True
        self._save(cfg["model_save_path"])
        print("[Seq2Seq] Training complete.\n")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def translate(self, sentence: str, max_len: int = 100) -> str:
        if not self._trained:
            return "[Model not trained. Call fit() first.]"

        self.model.eval()
        with torch.no_grad():
            src_ids = self.src_vocab.encode(sentence.lower())
            src_t   = torch.tensor(src_ids).unsqueeze(1).to(self.device)

            hidden, cell = self.model.encoder(src_t)

            dec_input = torch.tensor([self.trg_vocab.char2idx[SOS]]).to(self.device)
            output_ids = []

            for _ in range(max_len):
                pred, hidden, cell = self.model.decoder(dec_input, hidden, cell)
                top_idx = pred.argmax(dim=1).item()
                if top_idx == self.trg_vocab.char2idx[EOS]:
                    break
                output_ids.append(top_idx)
                dec_input = torch.tensor([top_idx]).to(self.device)

        return self.trg_vocab.decode(output_ids)

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def _save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state": self.model.state_dict(),
            "src_vocab":   self.src_vocab,
            "trg_vocab":   self.trg_vocab,
            "cfg":         self.cfg,
        }, path)
        print(f"[Seq2Seq] Model saved → {path}")

    def _load(self, path) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.src_vocab = checkpoint["src_vocab"]
        self.trg_vocab = checkpoint["trg_vocab"]
        self.cfg       = checkpoint["cfg"]
        self.model     = self._build_model()
        self.model.load_state_dict(checkpoint["model_state"])
        self._trained = True
        print(f"[Seq2Seq] Loaded pre-trained model from {path}")


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pairs = get_pairs()
    train, test = train_test_split(pairs)

    t = Seq2SeqTranslator()
    t.fit(train)

    print(f"\nBackend: {t.name}\n{'─'*40}")
    for p in test:
        pred = t.translate(p["hokkien"])
        print(f"  Hokkien    : {p['hokkien']}")
        print(f"  Reference  : {p['indonesian']}")
        print(f"  Prediction : {pred}")
        print()
