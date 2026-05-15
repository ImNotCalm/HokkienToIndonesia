# scripts/data_loader.py
# =============================================================================
# DATA LOADER
# =============================================================================
# Responsibility: load corpus.json and expose clean Python objects to the rest
# of the pipeline. No model logic lives here.
#
# Public API
# ----------
#   load_corpus()          → dict  (raw JSON as a Python dict)
#   get_pairs()            → list[dict]   each dict has "hokkien" & "indonesian"
#   get_vocabulary()       → dict  {hokkien_word: indonesian_word}
#   train_test_split(...)  → (train_list, test_list)

import json
import random
import sys
import os

# Allow running this file directly from /scripts
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import CORPUS_FILE


def load_corpus() -> dict:
    """Read corpus.json and return the raw parsed dictionary."""
    with open(CORPUS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def get_pairs() -> list[dict]:
    """
    Return a flat list of sentence pairs.

    Each item:
        {
          "id":         int,
          "hokkien":    str,   # source – romanized POJ
          "indonesian": str,   # target
          "english_gloss": str,
          "category":   str
        }
    """
    corpus = load_corpus()
    return corpus["pairs"]


def get_vocabulary() -> dict:
    """
    Return the word-level vocabulary mapping.
    Keys are Hokkien words, values are Indonesian translations.
    """
    corpus = load_corpus()
    return corpus.get("vocabulary", {})


def train_test_split(pairs: list[dict],
                     test_ratio: float = 0.2,
                     seed: int = 42) -> tuple[list[dict], list[dict]]:
    """
    Randomly split *pairs* into (train, test) sets.

    Parameters
    ----------
    pairs      : output of get_pairs()
    test_ratio : fraction of data for testing  (default 20 %)
    seed       : random seed for reproducibility

    Returns
    -------
    (train_pairs, test_pairs)
    """
    random.seed(seed)
    shuffled = pairs[:]
    random.shuffle(shuffled)
    n_test = max(1, int(len(shuffled) * test_ratio))
    return shuffled[n_test:], shuffled[:n_test]


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pairs = get_pairs()
    vocab = get_vocabulary()
    train, test = train_test_split(pairs)

    print(f"Total pairs  : {len(pairs)}")
    print(f"Train / Test : {len(train)} / {len(test)}")
    print(f"Vocabulary   : {len(vocab)} entries")
    print("\nFirst pair:")
    print(f"  Hokkien    : {pairs[0]['hokkien']}")
    print(f"  Indonesian : {pairs[0]['indonesian']}")
    print(f"  Gloss      : {pairs[0]['english_gloss']}")
