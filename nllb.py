# scripts/translators/nllb.py
# =============================================================================
# BACKEND 4 – META NLLB-200 via HuggingFace Transformers
# =============================================================================
# Strategy: use Meta's No Language Left Behind (NLLB-200) model.
# NLLB covers 200+ languages, including Hokkien (nan_Latn when available)
# and Indonesian (ind_Latn).
#
# Since dedicated Hokkien (Nan Min) is not yet in all NLLB checkpoints, we
# default to Traditional Chinese (zho_Hant) as the closest pivot.
# You can override src_lang in config.py.
#
# Pros  : state-of-the-art multilingual quality, no training required
# Cons  : ~600 MB download, needs transformers + sentencepiece installed,
#         GPU strongly recommended for real-time use

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from base_translator import BaseTranslator
from config import NLLB as NLLB_CFG


class NLLBTranslator(BaseTranslator):
    """
    Translation backend using Meta's NLLB-200 model.

    The model and tokenizer are loaded lazily on first translate() call
    to avoid slow startup when this backend is not active.
    """

    @property
    def name(self) -> str:
        return f"NLLB-200 ({NLLB_CFG['model_name'].split('/')[-1]})"

    def __init__(self):
        self._pipeline = None   # lazy-loaded
        self.cfg = NLLB_CFG

    def _load_pipeline(self):
        """
        Load the HuggingFace translation pipeline.
        Called once on first use.
        """
        try:
            from transformers import pipeline as hf_pipeline
        except ImportError:
            raise ImportError(
                "transformers is not installed.\n"
                "Install with:  pip install transformers sentencepiece sacremoses"
            )

        print(f"[NLLB] Loading model '{self.cfg['model_name']}' …")
        print(f"       src={self.cfg['src_lang']}  tgt={self.cfg['tgt_lang']}")
        print("       (first load may take a minute)\n")

        self._pipeline = hf_pipeline(
            task="translation",
            model=self.cfg["model_name"],
            src_lang=self.cfg["src_lang"],
            tgt_lang=self.cfg["tgt_lang"],
            max_length=self.cfg["max_length"],
            device=0 if self.cfg["device"] == "cuda" else -1,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def translate(self, sentence: str) -> str:
        """
        Translate a sentence using the NLLB pipeline.

        Note: If src_lang is set to 'zho_Hant' (Traditional Chinese) rather
        than a dedicated Hokkien code, the model still works on romanized
        Hokkien because NLLB's sentencepiece tokenizer is multilingual.
        For best results, pre-romanize Hokkien to Han characters when possible.
        """
        if self._pipeline is None:
            self._load_pipeline()

        result = self._pipeline(sentence)
        return result[0]["translation_text"]

    def translate_batch(self, sentences: list[str]) -> list[str]:
        """
        Translate a list of sentences in one batched call (more efficient).
        """
        if self._pipeline is None:
            self._load_pipeline()

        results = self._pipeline(sentences)
        return [r["translation_text"] for r in results]


# ---------------------------------------------------------------------------
# Smoke-test (requires transformers to be installed)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    t = NLLBTranslator()

    test_sentences = [
        "li chia-bah boe?",
        "goa ai tsia pn'g",
        "li ho bo?",
    ]

    print(f"Backend: {t.name}\n{'─'*40}")
    for s in test_sentences:
        print(f"  Hokkien    : {s}")
        print(f"  Indonesian : {t.translate(s)}")
        print()
