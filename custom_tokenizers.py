"""
custom_tokenizers.py
-------------
Modular tokenizer components for the Hokkien-Indonesian pipeline.
Each tokenizer class follows a common interface: tokenize(text) -> List[str]
Swap any tokenizer by passing a different instance into the pipeline.
"""

import re
import unicodedata
from abc import ABC, abstractmethod
from typing import List


# ─────────────────────────────────────────────
# Base Interface
# ─────────────────────────────────────────────

class BaseTokenizer(ABC):
    """Common interface all tokenizers must implement."""

    @abstractmethod
    def tokenize(self, text: str) -> List[str]:
        """Split text into tokens."""

    def detokenize(self, tokens: List[str]) -> str:
        """Reconstruct text from tokens (best-effort)."""
        return " ".join(tokens)

    def __repr__(self):
        return f"<{self.__class__.__name__}>"


# ─────────────────────────────────────────────
# POJ Tokenizer  (Pe̍h-ōe-jī romanization)
# ─────────────────────────────────────────────

class POJTokenizer(BaseTokenizer):
    """
    Tokenizes Hokkien written in Pe̍h-ōe-jī (POJ) romanization.

    Tone marks are OPTIONAL for the user: this tokenizer strips all POJ
    combining diacritics (macrons, dots above/below, acute/grave accents)
    during normalization so that "Li ho bo?" and "Lí hó bô?" are treated
    identically.  The lookup tables in FallbackModel are also pre-stripped,
    so both sides always match.
    """

    # Punctuation characters common in POJ text
    PUNCT_RE = re.compile(r'([，。！？、；：「」『』【】…—\.,!?;:\(\)\[\]])')

    @staticmethod
    def strip_tone_marks(text: str) -> str:
        """
        Remove POJ combining tone diacritics from Latin characters.

        Strategy: decompose to NFD (combining chars become separate code
        points), drop every code point whose Unicode category is Mn
        (Non-spacing Mark — i.e. combining diacriticals), then recompose
        to NFC.

        Examples
        --------
        "Lí hó bô?"  →  "Li ho bo?"
        "Pe̍h-ōe-jī" →  "Peh-oe-ji"
        "cha̍k"       →  "chak"
        "Góa"        →  "Goa"
        """
        nfd = unicodedata.normalize("NFD", text)
        stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
        return unicodedata.normalize("NFC", stripped)

    def normalize(self, text: str) -> str:
        """Full normalization pipeline: NFC → strip tones → lowercase-safe."""
        text = unicodedata.normalize("NFC", text)
        return self.strip_tone_marks(text)

    def tokenize(self, text: str) -> List[str]:
        text = self.normalize(text)
        # Split punctuation away from words
        text = self.PUNCT_RE.sub(r' \1 ', text)
        tokens = text.split()
        return [t for t in tokens if t]

    def detokenize(self, tokens: List[str]) -> str:
        result = " ".join(tokens)
        # Re-attach punctuation to the preceding word
        result = re.sub(r' ([，。！？、；：\.,!?;:])', r'\1', result)
        return result


# ─────────────────────────────────────────────
# Hanzi Tokenizer  (Traditional Chinese characters)
# ─────────────────────────────────────────────

class HanziTokenizer(BaseTokenizer):
    """
    Character-level tokenizer for Hokkien written in Hanzi (漢字).
    Each CJK character is its own token; ASCII words are kept whole.
    Optionally uses jieba for smarter word segmentation if available.
    """

    CJK_RE = re.compile(
        r'([\u4e00-\u9fff'          # CJK Unified
        r'\u3400-\u4dbf'           # Extension A
        r'\U00020000-\U0002a6df'   # Extension B
        r'\uf900-\ufaff'           # Compatibility
        r'\u3000-\u303f'           # CJK Symbols & Punct
        r'\uff00-\uffef])'         # Fullwidth / Halfwidth
    )

    def __init__(self, use_jieba: bool = False):
        self.use_jieba = use_jieba
        self._jieba = None
        if use_jieba:
            try:
                import jieba
                self._jieba = jieba
            except ImportError:
                print("[HanziTokenizer] jieba not installed; falling back to char-level.")
                self.use_jieba = False

    def tokenize(self, text: str) -> List[str]:
        text = unicodedata.normalize("NFC", text)
        if self.use_jieba and self._jieba:
            return list(self._jieba.cut(text, cut_all=False))
        # Character-level: split each CJK char, keep ASCII runs together
        text = self.CJK_RE.sub(r' \1 ', text)
        tokens = text.split()
        return [t for t in tokens if t]

    def detokenize(self, tokens: List[str]) -> str:
        # For Hanzi, tokens join without spaces (CJK convention)
        return "".join(tokens)


# ─────────────────────────────────────────────
# CJK Tokenizer  (Hokkien-Mandarin pivot script)
# ─────────────────────────────────────────────

class CJKTokenizer(BaseTokenizer):
    """
    Tokenizer for the Hokkien-Mandarin pivot path.
    Handles mixed CJK + romanization (some Hokkien texts blend both).
    Splits CJK characters individually and keeps Latin words whole.
    """

    SPLIT_RE = re.compile(
        r'([\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff'
        r'\u3000-\u303f\uff00-\uffef\u2e80-\u2eff])'
    )

    def tokenize(self, text: str) -> List[str]:
        text = unicodedata.normalize("NFC", text)
        text = self.SPLIT_RE.sub(r' \1 ', text)
        tokens = text.split()
        return [t for t in tokens if t]

    def detokenize(self, tokens: List[str]) -> str:
        parts = []
        for tok in tokens:
            if self.SPLIT_RE.match(tok):
                parts.append(tok)            # CJK – no leading space
            else:
                parts.append((" " if parts else "") + tok)
        return "".join(parts).strip()


# ─────────────────────────────────────────────
# Factory helper
# ─────────────────────────────────────────────

_REGISTRY = {
    "poj":   POJTokenizer,
    "hanzi": HanziTokenizer,
    "cjk":   CJKTokenizer,
}

def get_tokenizer(name: str, **kwargs) -> BaseTokenizer:
    """
    Instantiate a tokenizer by name.

    Args:
        name: one of 'poj', 'hanzi', 'cjk'
        **kwargs: forwarded to the tokenizer constructor

    Returns:
        BaseTokenizer instance
    """
    name = name.lower()
    if name not in _REGISTRY:
        raise ValueError(f"Unknown tokenizer '{name}'. Available: {list(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)
