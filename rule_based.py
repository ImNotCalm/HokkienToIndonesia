# scripts/translators/rule_based.py
# =============================================================================
# BACKEND 1 – RULE-BASED TRANSLATOR
# =============================================================================
# Strategy: deterministic lookup.
#
#   1. Check if the full sentence is in the corpus   → return exact match
#   2. If not, tokenise and look each word up in the vocabulary dict
#   3. Apply a handful of grammatical post-processing rules for Indonesian
#
# Pros  : instant, zero dependencies, fully explainable
# Cons  : can only translate sentences seen before (or composed of known words)

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import re
from base_translator import BaseTranslator
from data_loader import get_pairs, get_vocabulary


class RuleBasedTranslator(BaseTranslator):
    """
    Deterministic rule-based translator.

    Builds two lookup tables from the corpus:
      - sentence_map  : {normalized_hokkien → indonesian}
      - word_map      : {hokkien_word       → indonesian_word}
    """

    @property
    def name(self) -> str:
        return "Rule-Based"

    def __init__(self):
        # ── Sentence-level lookup ────────────────────────────────────────
        # Map every Hokkien sentence in the corpus (lowercased, stripped) to
        # its Indonesian translation.  This gives us exact matches instantly.
        self.sentence_map: dict[str, str] = {}

        # ── Word-level lookup ────────────────────────────────────────────
        # Built from the vocabulary section of corpus.json.
        self.word_map: dict[str, str] = {}

        self._build_lookups()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _normalize(self, text: str) -> str:
        """Lowercase + strip punctuation for consistent comparison."""
        text = text.lower().strip()
        text = re.sub(r"[?!.,;:\"']", "", text)
        return text

    def _build_lookups(self) -> None:
        """Populate sentence_map and word_map from the corpus files."""
        # Sentence map
        for pair in get_pairs():
            key = self._normalize(pair["hokkien"])
            self.sentence_map[key] = pair["indonesian"]

        # Word map
        self.word_map = get_vocabulary()

    def _word_translate(self, sentence: str) -> str:
        """
        Fall-back strategy: translate word-by-word using word_map.
        Words not found in the map are kept as-is (useful for names/numbers).
        """
        tokens = self._normalize(sentence).split()
        translated_tokens = []
        for token in tokens:
            translated_tokens.append(self.word_map.get(token, token))
        raw = " ".join(translated_tokens)
        return self._postprocess(raw)

    def _postprocess(self, text: str) -> str:
        """
        Light Indonesian grammar post-processing rules.

        Indonesian grammar differs from Hokkien in word order for questions,
        so we apply a few heuristics here.
        """
        # Capitalise first letter
        if text:
            text = text[0].upper() + text[1:]

        # If the sentence contains question words, ensure it ends with "?"
        question_words = ["apa", "siapa", "di mana", "kapan", "bagaimana", "berapa"]
        if any(q in text.lower() for q in question_words) and not text.endswith("?"):
            text = text.rstrip(".") + "?"

        return text

    # ------------------------------------------------------------------
    # Public API (implements BaseTranslator)
    # ------------------------------------------------------------------

    def translate(self, sentence: str) -> str:
        """
        Translate a Hokkien sentence to Indonesian.

        Priority:
          1. Exact sentence match from corpus
          2. Word-by-word lookup with post-processing
        """
        key = self._normalize(sentence)

        # ── Step 1: exact sentence lookup ───────────────────────────────
        if key in self.sentence_map:
            return self.sentence_map[key]

        # ── Step 2: word-by-word fallback ───────────────────────────────
        word_result = self._word_translate(sentence)
        return word_result


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    t = RuleBasedTranslator()

    test_sentences = [
        "li chia-bah boe?",        # in corpus  → exact match
        "goa ai tsia pn'g",        # in corpus
        "li ho bo?",               # in corpus
        "wa boe-hiáu",             # NOT in corpus, but words in vocab
        "li tsia pn'g boe?",       # mixed – creative sentence
    ]

    print(f"Backend: {t.name}\n{'─'*40}")
    for s in test_sentences:
        print(f"  Hokkien    : {s}")
        print(f"  Indonesian : {t.translate(s)}")
        print()
