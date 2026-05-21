"""
dataset.py
----------
Loads and preprocesses the Hokkien-Indonesian parallel corpus.
Returns clean (source, target) pairs grouped by script type.
"""

import json
import random
from pathlib import Path
from typing import List, Tuple, Dict, Optional


# ─────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────

class TranslationPair:
    __slots__ = ("source", "target", "domain", "script")

    def __init__(self, source: str, target: str, domain: str = "", script: str = ""):
        self.source = source
        self.target = target
        self.domain = domain
        self.script = script          # 'poj' | 'hanzi' | 'cjk'

    def __repr__(self):
        return f"TranslationPair(src={self.source!r}, tgt={self.target!r}, script={self.script})"


class HokkienDataset:
    """Holds all translation pairs and exposes split/filter helpers."""

    def __init__(self, pairs: List[TranslationPair]):
        self.pairs = pairs

    # ── Filtering ────────────────────────────

    def by_script(self, script: str) -> "HokkienDataset":
        return HokkienDataset([p for p in self.pairs if p.script == script])

    def by_domain(self, domain: str) -> "HokkienDataset":
        return HokkienDataset([p for p in self.pairs if p.domain == domain])

    def vocab_only(self) -> "HokkienDataset":
        """Return only single-word vocabulary entries."""
        return HokkienDataset([p for p in self.pairs if p.domain.startswith("vocab:")])

    def sentences_only(self) -> "HokkienDataset":
        """Return only full-sentence entries (excludes vocab)."""
        return HokkienDataset([p for p in self.pairs if not p.domain.startswith("vocab:")])

    # ── Train / validation split ─────────────

    def split(self, val_ratio: float = 0.1, seed: int = 42):
        """Returns (train_dataset, val_dataset)."""
        pairs = list(self.pairs)
        random.seed(seed)
        random.shuffle(pairs)
        cut = max(1, int(len(pairs) * val_ratio))
        return HokkienDataset(pairs[cut:]), HokkienDataset(pairs[:cut])

    # ── Convenience ──────────────────────────

    def as_pairs(self) -> List[Tuple[str, str]]:
        return [(p.source, p.target) for p in self.pairs]

    def stats(self) -> Dict:
        scripts = {}
        domains = {}
        for p in self.pairs:
            scripts[p.script] = scripts.get(p.script, 0) + 1
            # Bucket vocab: entries under "vocab:*"
            bucket = "vocab" if p.domain.startswith("vocab:") else p.domain
            domains[bucket] = domains.get(bucket, 0) + 1
        return {"total": len(self.pairs), "by_script": scripts, "by_domain": domains}

    def __len__(self):
        return len(self.pairs)

    def __iter__(self):
        return iter(self.pairs)


# ─────────────────────────────────────────────
# Loader
# ─────────────────────────────────────────────

class DatasetLoader:
    """
    Loads dataset.json and returns a HokkienDataset.
    Swap the path to point at a different corpus file.
    """

    DEFAULT_PATH = Path(__file__).parent / "data" / "dataset.json"

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else self.DEFAULT_PATH

    def load(self) -> HokkienDataset:
        with open(self.path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        pairs: List[TranslationPair] = []

        # ── Vocabulary (single-word entries) ─────────────────────────────────
        # The vocabulary block is a dict of category → list of word entries.
        # Each entry has "poj", "hanzi", and "indonesian" keys.
        # We emit two TranslationPairs per entry: one POJ, one Hanzi.
        vocab_block = raw.get("vocabulary", {})
        for category, entries in vocab_block.items():
            if category == "description" or not isinstance(entries, list):
                continue
            for item in entries:
                if "poj" in item and "indonesian" in item:
                    pairs.append(TranslationPair(
                        source=item["poj"],
                        target=item["indonesian"],
                        domain=f"vocab:{category}",
                        script="poj",
                    ))
                if "hanzi" in item and "indonesian" in item:
                    pairs.append(TranslationPair(
                        source=item["hanzi"],
                        target=item["indonesian"],
                        domain=f"vocab:{category}",
                        script="hanzi",
                    ))

        # ── Sentence pairs (POJ) ─────────────────────────────────────────────
        for item in raw.get("poj_indonesian", []):
            pairs.append(TranslationPair(
                source=item["source"],
                target=item["target"],
                domain=item.get("domain", ""),
                script="poj",
            ))

        # ── Sentence pairs (Hanzi) ───────────────────────────────────────────
        for item in raw.get("hanzi_indonesian", []):
            pairs.append(TranslationPair(
                source=item["source"],
                target=item["target"],
                domain=item.get("domain", ""),
                script="hanzi",
            ))

        # ── Hokkien-Mandarin pivot ───────────────────────────────────────────
        for item in raw.get("hokkien_mandarin_pivot", []):
            pairs.append(TranslationPair(
                source=item["hokkien_poj"],
                target=item["indonesian"],
                domain="pivot",
                script="poj",
            ))
            pairs.append(TranslationPair(
                source=item["mandarin"],
                target=item["indonesian"],
                domain="pivot",
                script="cjk",
            ))

        return HokkienDataset(pairs)

    def vocab_lookup(self) -> Dict[str, str]:
        """
        Return a flat {word: indonesian} dict built purely from the vocabulary
        block, covering both POJ and Hanzi keys. Used by WordByWordModel.
        """
        with open(self.path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        lookup: Dict[str, str] = {}
        vocab_block = raw.get("vocabulary", {})
        for category, entries in vocab_block.items():
            if category == "description" or not isinstance(entries, list):
                continue
            for item in entries:
                if "poj" in item and "indonesian" in item:
                    lookup[item["poj"]] = item["indonesian"]
                if "hanzi" in item and "indonesian" in item:
                    lookup[item["hanzi"]] = item["indonesian"]
        return lookup
