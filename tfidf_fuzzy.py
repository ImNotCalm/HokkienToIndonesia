# scripts/translators/tfidf_fuzzy.py
# =============================================================================
# BACKEND 2 – TF-IDF FUZZY RETRIEVAL TRANSLATOR
# =============================================================================
# Strategy: given a new Hokkien sentence, find the *most similar* sentence in
# the training corpus (using TF-IDF cosine similarity) and return its paired
# Indonesian translation.
#
# This is a retrieval-augmented approach:  no token-level translation happens.
# Instead the model asks "which sentence do I already know that looks most like
# this one?" and returns that sentence's translation.
#
# Pros  : handles unseen sentences gracefully, still no GPU needed
# Cons  : output is always one of the known translations; can't compose new ones

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from base_translator import BaseTranslator
from data_loader import get_pairs


class TFIDFFuzzyTranslator(BaseTranslator):
    """
    TF-IDF cosine similarity retrieval translator.

    During fit():
        - Build a TF-IDF matrix over all Hokkien sentences in the corpus.

    During translate():
        - Vectorise the input with the same vectoriser.
        - Find the corpus sentence with highest cosine similarity.
        - Return its Indonesian translation.
    """

    @property
    def name(self) -> str:
        return "TF-IDF Fuzzy"

    def __init__(self):
        self.vectorizer   = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.tfidf_matrix = None      # shape: (n_corpus, n_features)
        self.corpus_pairs: list[dict] = []

        # Auto-fit on the full corpus when constructed
        self.fit(get_pairs())

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, pairs: list[dict]) -> None:
        """
        Build the TF-IDF index from a list of sentence pairs.

        We use character-level n-grams (char_wb, 2–4 grams) because Hokkien
        in POJ shares character patterns more reliably at the sub-word level
        than at the word level.
        """
        self.corpus_pairs = pairs
        hokkien_sentences = [p["hokkien"].lower() for p in pairs]

        # Fit the vectoriser and transform all corpus sentences at once.
        # tfidf_matrix[i] is the feature vector for corpus_pairs[i].
        self.tfidf_matrix = self.vectorizer.fit_transform(hokkien_sentences)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def translate(self, sentence: str) -> str:
        """
        Find the nearest-neighbour sentence and return its translation.

        Steps
        -----
        1. Transform the input sentence into the TF-IDF feature space.
        2. Compute cosine similarity against every row of tfidf_matrix.
        3. Return the Indonesian sentence paired with the highest-scoring row.
        """
        if self.tfidf_matrix is None:
            raise RuntimeError("Translator not fitted. Call fit() first.")

        # Step 1 – vectorise input (returns a (1, n_features) sparse matrix)
        query_vec = self.vectorizer.transform([sentence.lower()])

        # Step 2 – cosine similarity → shape (1, n_corpus)
        sims = cosine_similarity(query_vec, self.tfidf_matrix)[0]

        # Step 3 – pick the best match
        best_idx   = int(np.argmax(sims))
        best_score = sims[best_idx]
        best_pair  = self.corpus_pairs[best_idx]

        # Low confidence warning (score < 0.1 means very little overlap)
        if best_score < 0.10:
            return f"[Low confidence ({best_score:.2f})] {best_pair['indonesian']}"

        return best_pair["indonesian"]

    def translate_with_details(self, sentence: str) -> dict:
        """Extended version that also returns the matched source & score."""
        query_vec  = self.vectorizer.transform([sentence.lower()])
        sims       = cosine_similarity(query_vec, self.tfidf_matrix)[0]
        best_idx   = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        best_pair  = self.corpus_pairs[best_idx]
        return {
            "translation":    best_pair["indonesian"],
            "matched_source": best_pair["hokkien"],
            "similarity":     round(best_score, 4),
        }


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    t = TFIDFFuzzyTranslator()

    test_cases = [
        "li chia-bah boe?",       # exact match in corpus
        "chiah-pah boe?",         # near-synonym of above
        "goa ai khi",             # partial match
        "li kóng sim-mih?",       # unseen but related
    ]

    print(f"Backend: {t.name}\n{'─'*40}")
    for s in test_cases:
        details = t.translate_with_details(s)
        print(f"  Input      : {s}")
        print(f"  Output     : {details['translation']}")
        print(f"  Matched    : {details['matched_source']}  (sim={details['similarity']})")
        print()
