"""
models.py
---------
Modular model wrappers for the Hokkien-Indonesian translation pipeline.

Supported back-ends
-------------------
* NLLBModel      – wraps facebook/nllb-200-distilled-600M for direct fine-tuning
                   (POJ path and Hanzi path both use this)
* TwoHopModel    – chains two NLLBModel instances: Hokkien → Mandarin → Indonesian
* FallbackModel  – pure dictionary lookup (no GPU needed; used as a safe fallback)

All models implement the same interface:
    model.translate(text: str) -> str

Swap models by changing which class is instantiated in the pipeline.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Dict

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Base Interface
# ─────────────────────────────────────────────

class BaseModel(ABC):
    """Every translation back-end must implement this interface."""

    @abstractmethod
    def translate(self, text: str) -> str:
        """Translate one sentence and return the Indonesian string."""

    def batch_translate(self, texts: list[str]) -> list[str]:
        """Default: translate sequentially. Override for true batching."""
        return [self.translate(t) for t in texts]

    def save(self, path: str | Path):
        raise NotImplementedError(f"{self.__class__.__name__} does not support save().")

    def load(self, path: str | Path):
        raise NotImplementedError(f"{self.__class__.__name__} does not support load().")


# ─────────────────────────────────────────────
# Fallback: dictionary-based model
# ─────────────────────────────────────────────

class FallbackModel(BaseModel):
    """
    Dictionary look-up translation covering all three paths:
      - Direct POJ  → Indonesian
      - Direct Hanzi → Indonesian
      - Two-hop: Hokkien (POJ) → Mandarin pivot → Indonesian

    Lookup is normalised (stripped, NFC) so tokenizer round-trips
    don't break exact matches.
    """

    def __init__(
        self,
        direct_lookup: Optional[Dict[str, str]] = None,
        pivot_to_mandarin: Optional[Dict[str, str]] = None,
        mandarin_to_indonesian: Optional[Dict[str, str]] = None,
    ):
        import unicodedata
        self._norm = lambda s: unicodedata.normalize("NFC", s.strip())

        self._direct: Dict[str, str] = {
            self._norm(k): v for k, v in (direct_lookup or {}).items()
        }
        # hop-1 table: Hokkien POJ → Mandarin
        self._poj_to_mandarin: Dict[str, str] = {
            self._norm(k): v for k, v in (pivot_to_mandarin or {}).items()
        }
        # hop-2 table: Mandarin → Indonesian  (also used standalone for Hanzi/CJK input)
        self._mandarin_to_id: Dict[str, str] = {
            self._norm(k): v for k, v in (mandarin_to_indonesian or {}).items()
        }

    @classmethod
    def from_dataset(cls, dataset) -> "FallbackModel":
        """
        Build all three lookup tables from a HokkienDataset.
        Reads poj, hanzi, cjk, and pivot script entries automatically.
        """
        import unicodedata
        norm = lambda s: unicodedata.normalize("NFC", s.strip())

        direct: Dict[str, str] = {}
        poj_to_mandarin: Dict[str, str] = {}
        mandarin_to_id: Dict[str, str] = {}

        for pair in dataset:
            src = norm(pair.source)
            tgt = pair.target

            if pair.script in ("poj", "hanzi", "cjk"):
                # All direct paths go into the main lookup
                direct[src] = tgt

            if pair.domain == "pivot":
                # pivot entries in the dataset are duplicated:
                # one poj→id and one cjk→id; we need the raw JSON pivot table
                # for the Mandarin intermediate, handled separately below.
                pass

        # Load raw pivot table to build the two-hop lookups
        try:
            import json
            from pathlib import Path
            raw_path = Path(__file__).parent / "data" / "dataset.json"
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
            for item in raw.get("hokkien_mandarin_pivot", []):
                hok = norm(item["hokkien_poj"])
                man = norm(item["mandarin"])
                ind = item["indonesian"]
                poj_to_mandarin[hok] = man
                mandarin_to_id[man] = ind
                # Also add Mandarin → Indonesian into direct so Hanzi/CJK
                # input can resolve through the same table
                direct[man] = ind
        except Exception as e:
            logger.warning(f"Could not load pivot table: {e}")

        return cls(direct, poj_to_mandarin, mandarin_to_id)

    # ── Core lookup ──────────────────────────

    @staticmethod
    def _strip_tone_marks(text: str) -> str:
        """
        Strip POJ combining tone diacritics (dots, macrons on vowels) so that
        unicode variants of the same syllable resolve to the same key.
        Keeps base letters and ASCII punctuation intact.
        """
        import unicodedata
        # Decompose to NFD so combining chars are separate code points
        nfd = unicodedata.normalize("NFD", text)
        # Drop combining diacritical marks (category Mn)
        return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")

    def translate(self, text: str) -> str:
        import unicodedata
        key = unicodedata.normalize("NFC", text.strip())

        # 1. Direct hit (covers POJ, Hanzi, CJK, and Mandarin from pivot)
        if key in self._direct:
            return self._direct[key]

        # 2. Two-hop: POJ → Mandarin → Indonesian
        if key in self._poj_to_mandarin:
            mandarin = self._poj_to_mandarin[key]
            if mandarin in self._mandarin_to_id:
                logger.debug(f"Two-hop via Mandarin: {key!r} → {mandarin!r}")
                return self._mandarin_to_id[mandarin]

        # 3. Tone-stripped match (handles unicode variant POJ input)
        stripped_key = self._strip_tone_marks(key)
        for src, tgt in self._direct.items():
            if self._strip_tone_marks(src) == stripped_key:
                return tgt
        for src, tgt in self._poj_to_mandarin.items():
            if self._strip_tone_marks(src) == stripped_key:
                mandarin = self._poj_to_mandarin[src]
                if mandarin in self._mandarin_to_id:
                    return self._mandarin_to_id[mandarin]

        # 4. Case-insensitive partial match (Latin scripts)
        key_lower = key.lower()
        for src, tgt in self._direct.items():
            if key_lower == src.lower():
                return tgt
        for src, tgt in self._direct.items():
            if key_lower in src.lower():
                return f"[~] {tgt}"

        return f"[?] Tidak ada terjemahan untuk: {text!r}"

    def add_entry(self, source: str, target: str, script: str = "poj"):
        import unicodedata
        key = unicodedata.normalize("NFC", source.strip())
        self._direct[key] = target

    def stats(self) -> Dict:
        return {
            "direct_entries": len(self._direct),
            "pivot_poj_to_mandarin": len(self._poj_to_mandarin),
            "pivot_mandarin_to_id": len(self._mandarin_to_id),
        }

    def __len__(self):
        return len(self._direct)


# ─────────────────────────────────────────────
# NLLB fine-tune wrapper
# ─────────────────────────────────────────────

class NLLBModel(BaseModel):
    """
    Wraps HuggingFace facebook/nllb-200-distilled-600M.

    Parameters
    ----------
    src_lang : str
        NLLB language code for the source language.
        POJ path   → 'min_Latn'  (Southern Min / Hokkien in Latin script)
        Hanzi path → 'zho_Hant'  (Traditional Chinese)
        Pivot leg  → 'zho_Hans'  (Simplified Chinese / Mandarin)
    tgt_lang : str
        NLLB language code for the target language.
        Always 'ind_Latn' (Indonesian) for this pipeline.
    checkpoint : str
        HuggingFace model ID or local path. Defaults to distilled-600M.
    device : str
        'cpu', 'cuda', or 'mps'.
    max_new_tokens : int
        Generation budget.
    """

    DEFAULT_CHECKPOINT = "facebook/nllb-200-distilled-600M"

    def __init__(
        self,
        src_lang: str = "min_Latn",
        tgt_lang: str = "ind_Latn",
        checkpoint: str = DEFAULT_CHECKPOINT,
        device: str = "cpu",
        max_new_tokens: int = 128,
    ):
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.checkpoint = checkpoint
        self.device = device
        self.max_new_tokens = max_new_tokens

        self._tokenizer = None
        self._model = None
        self._loaded = False

    # ── Lazy loading ─────────────────────────

    def _ensure_loaded(self):
        if self._loaded:
            return
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            import torch

            logger.info(f"Loading NLLB model: {self.checkpoint}")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.checkpoint,
                src_lang=self.src_lang,
            )
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.checkpoint)
            self._model.to(self.device)
            self._model.eval()
            self._loaded = True
            logger.info("Model loaded successfully.")
        except ImportError:
            raise ImportError(
                "transformers and torch are required for NLLBModel.\n"
                "Install with: pip install transformers torch sentencepiece"
            )

    # ── Inference ────────────────────────────

    def translate(self, text: str) -> str:
        import torch
        self._ensure_loaded()

        inputs = self._tokenizer(text, return_tensors="pt").to(self.device)
        tgt_lang_id = self._tokenizer.convert_tokens_to_ids(self.tgt_lang)

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                forced_bos_token_id=tgt_lang_id,
                max_new_tokens=self.max_new_tokens,
                num_beams=4,
            )
        return self._tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]

    def batch_translate(self, texts: list[str]) -> list[str]:
        import torch
        self._ensure_loaded()

        inputs = self._tokenizer(texts, return_tensors="pt", padding=True).to(self.device)
        tgt_lang_id = self._tokenizer.convert_tokens_to_ids(self.tgt_lang)

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                forced_bos_token_id=tgt_lang_id,
                max_new_tokens=self.max_new_tokens,
                num_beams=4,
            )
        return self._tokenizer.batch_decode(output_ids, skip_special_tokens=True)

    # ── Persistence ──────────────────────────

    def save(self, path: str | Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._ensure_loaded()
        self._model.save_pretrained(path)
        self._tokenizer.save_pretrained(path)
        logger.info(f"Model saved to {path}")

    def load(self, path: str | Path):
        """Load a previously fine-tuned checkpoint from disk."""
        self.checkpoint = str(path)
        self._loaded = False   # force reload on next translate()
        self._ensure_loaded()

    # ── Fine-tuning ──────────────────────────

    def fine_tune(self, dataset, epochs: int = 3, batch_size: int = 8, lr: float = 5e-5, output_dir: str = "checkpoints/nllb"):
        """
        Fine-tune on a HokkienDataset.

        Requirements: transformers, torch, datasets, evaluate, sacrebleu
        Install: pip install transformers torch datasets evaluate sacrebleu
        """
        try:
            from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq
            from datasets import Dataset as HFDataset
            import evaluate
        except ImportError:
            raise ImportError("Install: pip install transformers torch datasets evaluate sacrebleu")

        self._ensure_loaded()

        pairs = dataset.as_pairs()
        hf_data = HFDataset.from_dict({
            "source": [p[0] for p in pairs],
            "target": [p[1] for p in pairs],
        })

        def preprocess(examples):
            model_inputs = self._tokenizer(
                examples["source"], max_length=128, truncation=True, padding="max_length"
            )
            with self._tokenizer.as_target_tokenizer():
                labels = self._tokenizer(
                    examples["target"], max_length=128, truncation=True, padding="max_length"
                )
            model_inputs["labels"] = labels["input_ids"]
            return model_inputs

        tokenized = hf_data.map(preprocess, batched=True)

        training_args = Seq2SeqTrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            learning_rate=lr,
            predict_with_generate=True,
            save_strategy="epoch",
            logging_steps=10,
            fp16=self.device == "cuda",
        )

        trainer = Seq2SeqTrainer(
            model=self._model,
            args=training_args,
            train_dataset=tokenized,
            data_collator=DataCollatorForSeq2Seq(self._tokenizer, model=self._model),
        )

        trainer.train()
        self.save(output_dir)
        logger.info(f"Fine-tuning complete. Checkpoint at {output_dir}")


# ─────────────────────────────────────────────
# Two-Hop model  (Hokkien → Mandarin → Indonesian)
# ─────────────────────────────────────────────

class TwoHopModel(BaseModel):
    """
    Implements the two-hop path from the architecture diagram:
        Hokkien (CJK) → Mandarin → Indonesian

    hop1_model : BaseModel   Hokkien → Mandarin  (e.g. NLLBModel src=zho_Hant, tgt=zho_Hans)
    hop2_model : BaseModel   Mandarin → Indonesian (e.g. NLLBModel src=zho_Hans, tgt=ind_Latn)

    Both hops are replaceable independently.
    """

    def __init__(self, hop1_model: BaseModel, hop2_model: BaseModel):
        self.hop1 = hop1_model
        self.hop2 = hop2_model

    def translate(self, text: str) -> str:
        intermediate = self.hop1.translate(text)
        logger.debug(f"Two-hop intermediate: {intermediate!r}")
        return self.hop2.translate(intermediate)

    def batch_translate(self, texts: list[str]) -> list[str]:
        intermediates = self.hop1.batch_translate(texts)
        return self.hop2.batch_translate(intermediates)


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def get_model(name: str, **kwargs) -> BaseModel:
    """
    Instantiate a model by name.

    name options: 'nllb', 'two_hop', 'fallback'
    """
    registry = {
        "nllb": NLLBModel,
        "fallback": FallbackModel,
    }
    if name == "two_hop":
        hop1 = NLLBModel(src_lang="zho_Hant", tgt_lang="zho_Hans", **kwargs)
        hop2 = NLLBModel(src_lang="zho_Hans", tgt_lang="ind_Latn", **kwargs)
        return TwoHopModel(hop1, hop2)
    if name not in registry:
        raise ValueError(f"Unknown model '{name}'. Available: {list(registry) + ['two_hop']}")
    return registry[name](**kwargs)
