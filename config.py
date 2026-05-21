# config.py
# =============================================================================
# PROJECT CONFIGURATION
# =============================================================================
# Central configuration file. Change settings here to affect the whole pipeline.
# This is the single source of truth for file paths, model choices, and tuning.

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

CORPUS_FILE = os.path.join("corpus.json")

# ---------------------------------------------------------------------------
# Active translator
# ---------------------------------------------------------------------------
# Switch the value below to change which backend is used everywhere.
# Registered names (defined in translator_registry.py):
#   "rule_based"     – deterministic dictionary + pattern rules, no ML, instant
#   "tfidf_fuzzy"    – TF-IDF cosine similarity over the parallel corpus
#   "seq2seq"        – character-level LSTM encoder-decoder (trains on corpus)
#   "nllb"           – Meta NLLB-200 via HuggingFace (requires ~3 GB VRAM)
ACTIVE_TRANSLATOR = "rule_based"

# ---------------------------------------------------------------------------
# Seq2Seq training hyper-parameters (only used when ACTIVE_TRANSLATOR="seq2seq")
# ---------------------------------------------------------------------------
SEQ2SEQ = {
    "embedding_dim": 64,
    "hidden_dim":    128,
    "num_layers":    1,
    "dropout":       0.3,
    "epochs":        200,
    "batch_size":    4,
    "learning_rate": 1e-3,
    "teacher_forcing_ratio": 0.5,
    "model_save_path": os.path.join(MODELS_DIR, "seq2seq.pt"),
}

# ---------------------------------------------------------------------------
# NLLB settings (only used when ACTIVE_TRANSLATOR="nllb")
# ---------------------------------------------------------------------------
NLLB = {
    "model_name":  "facebook/nllb-200-distilled-600M",
    "src_lang":    "zho_Hant",   # closest supported; swap to "nan_Latn" if available
    "tgt_lang":    "ind_Latn",
    "max_length":  128,
    "device":      "cpu",        # "cuda" if GPU is available
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = "INFO"
