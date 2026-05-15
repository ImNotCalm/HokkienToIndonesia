# scripts/translator_registry.py
# =============================================================================
# TRANSLATOR REGISTRY
# =============================================================================
# This is the single place that maps a string name (used in config.py) to a
# concrete translator class.
#
# To add a new backend:
#   1. Create scripts/translators/my_backend.py implementing BaseTranslator
#   2. Import it here and add one line to REGISTRY
#   3. Set ACTIVE_TRANSLATOR = "my_backend" in config.py
#
# That's it.  Nothing else in the codebase needs to change.

from rule_based import RuleBasedTranslator
from tfidf_fuzzy import TFIDFFuzzyTranslator
from seq2seq import Seq2SeqTranslator
from nllb import NLLBTranslator

# ── Registry dict ─────────────────────────────────────────────────────────
# Keys must match the names used in config.py → ACTIVE_TRANSLATOR
REGISTRY: dict[str, type] = {
    "rule_based":  RuleBasedTranslator,
    "tfidf_fuzzy": TFIDFFuzzyTranslator,
    "seq2seq":     Seq2SeqTranslator,
    "nllb":        NLLBTranslator,
}


def get_translator(name: str = None):
    """
    Instantiate and return the requested translator.

    Parameters
    ----------
    name : str, optional
        Registry key. If None, reads ACTIVE_TRANSLATOR from config.py.

    Returns
    -------
    BaseTranslator instance
    """
    if name is None:
        from config import ACTIVE_TRANSLATOR
        name = ACTIVE_TRANSLATOR

    if name not in REGISTRY:
        available = ", ".join(REGISTRY.keys())
        raise ValueError(
            f"Unknown translator '{name}'. "
            f"Available: {available}"
        )

    return REGISTRY[name]()


def list_translators() -> list[str]:
    """Return a list of all registered translator names."""
    return list(REGISTRY.keys())


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Registered translators:", list_translators())
    t = get_translator("rule_based")
    print(f"Active backend: {t.name}")
    print(t.translate("li"))
