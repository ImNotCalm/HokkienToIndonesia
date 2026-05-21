"""
dataset.py
----------
Loads and preprocesses the Hokkien-Indonesian parallel corpus.
Returns clean (source, target) pairs grouped by script type.
Supports both Hokkien→Indonesian and Indonesian→Hokkien directions.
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
        self.script = script   # 'poj' | 'hanzi' | 'cjk' | 'indonesian'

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
        return HokkienDataset([p for p in self.pairs if p.domain.startswith("vocab:")])

    def sentences_only(self) -> "HokkienDataset":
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
    Loads dataset.json and returns HokkienDataset instances.
    Supports both forward (Hokkien→ID) and reverse (ID→Hokkien) directions.
    """

    DEFAULT_PATH = Path(__file__).parent / "data" / "dataset.json"

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else self.DEFAULT_PATH

    def _raw(self) -> dict:
        with open(self.path, "r", encoding="utf-8") as f:
            return json.load(f)

    # ── Forward: Hokkien → Indonesian ────────

    def load(self) -> HokkienDataset:
        """Load all pairs with Hokkien as source, Indonesian as target."""
        raw = self._raw()
        pairs: List[TranslationPair] = []

        # Vocabulary single-word entries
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

        # POJ sentence pairs
        for item in raw.get("poj_indonesian", []):
            pairs.append(TranslationPair(
                source=item["source"],
                target=item["target"],
                domain=item.get("domain", ""),
                script="poj",
            ))

        # Hanzi sentence pairs
        for item in raw.get("hanzi_indonesian", []):
            pairs.append(TranslationPair(
                source=item["source"],
                target=item["target"],
                domain=item.get("domain", ""),
                script="hanzi",
            ))

        # Pivot pairs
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

    # ── Reverse: Indonesian → Hokkien ────────

    def load_reverse(self) -> HokkienDataset:
        """
        Load all pairs with Indonesian as source, Hokkien (POJ) as target.
        Derived automatically by swapping source/target from the forward data.
        Only POJ targets are included (not Hanzi) so output is readable without
        a CJK font.
        """
        raw = self._raw()
        pairs: List[TranslationPair] = []

        # Vocabulary: indonesian → poj
        vocab_block = raw.get("vocabulary", {})
        for category, entries in vocab_block.items():
            if category == "description" or not isinstance(entries, list):
                continue
            for item in entries:
                if "poj" in item and "indonesian" in item:
                    pairs.append(TranslationPair(
                        source=item["indonesian"],
                        target=item["poj"],
                        domain=f"vocab:{category}",
                        script="indonesian",
                    ))

        # POJ sentence pairs reversed
        for item in raw.get("poj_indonesian", []):
            pairs.append(TranslationPair(
                source=item["target"],   # Indonesian
                target=item["source"],   # POJ
                domain=item.get("domain", ""),
                script="indonesian",
            ))

        # Hanzi sentence pairs reversed (point to Hanzi target, still useful)
        for item in raw.get("hanzi_indonesian", []):
            pairs.append(TranslationPair(
                source=item["target"],   # Indonesian
                target=item["source"],   # Hanzi
                domain=item.get("domain", "") + ":hanzi",
                script="indonesian",
            ))

        # Pivot reversed: indonesian → hokkien POJ
        for item in raw.get("hokkien_mandarin_pivot", []):
            pairs.append(TranslationPair(
                source=item["indonesian"],
                target=item["hokkien_poj"],
                domain="pivot",
                script="indonesian",
            ))

        return HokkienDataset(pairs)

    # ── Vocabulary helpers ────────────────────

    def vocab_lookup(self) -> Dict[str, str]:
        """
        {hokkien_poj_word: indonesian} from vocabulary block.
        Used by WordByWordModel (forward direction).
        """
        raw = self._raw()
        lookup: Dict[str, str] = {}
        for category, entries in raw.get("vocabulary", {}).items():
            if category == "description" or not isinstance(entries, list):
                continue
            for item in entries:
                if "poj" in item and "indonesian" in item:
                    lookup[item["poj"]] = item["indonesian"]
                if "hanzi" in item and "indonesian" in item:
                    lookup[item["hanzi"]] = item["indonesian"]
        return lookup

    def reverse_vocab_lookup(self) -> Dict[str, str]:
        """
        {indonesian_word: hokkien_poj} from vocabulary block.
        Used by IndonesianToHokkienModel (reverse direction).
        Multi-word Indonesian translations (e.g. "di mana") are indexed whole.
        """
        raw = self._raw()
        lookup: Dict[str, str] = {}
        for category, entries in raw.get("vocabulary", {}).items():
            if category == "description" or not isinstance(entries, list):
                continue
            for item in entries:
                if "poj" in item and "indonesian" in item:
                    indo = item["indonesian"].strip().lower()
                    # Only add if not already present (first entry wins for
                    # ambiguous Indonesian words like "sangat" → multiple POJ)
                    if indo not in lookup:
                        lookup[indo] = item["poj"]
        return lookup
