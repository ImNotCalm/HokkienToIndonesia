# scripts/base_translator.py
# =============================================================================
# BASE TRANSLATOR  (Abstract Interface)
# =============================================================================
# Every translation backend must inherit from BaseTranslator and implement the
# two abstract methods below.  The rest of the system interacts only with this
# interface, which is what makes swapping models easy.

from abc import ABC, abstractmethod


class BaseTranslator(ABC):
    """
    Abstract base class for all translation backends.

    Subclasses must implement:
        translate(sentence: str) -> str
        name() -> str
    """

    # ------------------------------------------------------------------
    # Required overrides
    # ------------------------------------------------------------------

    @abstractmethod
    def translate(self, sentence: str) -> str:
        """
        Translate a single Hokkien sentence to Indonesian.

        Parameters
        ----------
        sentence : str
            A raw Hokkien sentence in POJ romanization.

        Returns
        -------
        str
            The Indonesian translation.
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of this backend, e.g. 'Rule-Based'."""
        ...

    # ------------------------------------------------------------------
    # Optional hooks (override if your model needs them)
    # ------------------------------------------------------------------

    def fit(self, pairs: list[dict]) -> None:
        """
        Train or fine-tune on a list of sentence pairs.
        Pairs look like: [{"hokkien": ..., "indonesian": ...}, ...]

        Default: no-op (for models that don't need training).
        """
        pass

    def evaluate(self, test_pairs: list[dict]) -> dict:
        """
        Run translation on each test pair and compute simple accuracy metrics.

        Returns a dict with keys:
            exact_match   – fraction of predictions matching the reference exactly
            predictions   – list of (source, reference, prediction) tuples
        """
        correct = 0
        predictions = []
        for pair in test_pairs:
            src  = pair["hokkien"]
            ref  = pair["indonesian"].strip().lower()
            pred = self.translate(src).strip().lower()
            match = pred == ref
            if match:
                correct += 1
            predictions.append({
                "source":     src,
                "reference":  pair["indonesian"],
                "prediction": self.translate(src),
                "match":      match,
            })

        return {
            "exact_match": correct / len(test_pairs) if test_pairs else 0.0,
            "predictions": predictions,
        }

    def __repr__(self) -> str:
        return f"<Translator: {self.name}>"
