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
from typing import Optional, Dict, List

logger = logging.getLogger(__name__)

# Lazy import so the module loads even without disambiguator present
try:
    from disambiguator import ContextDisambiguator as _ContextDisambiguator
    _DISAMBIGUATOR_AVAILABLE = True
except ImportError:
    _DISAMBIGUATOR_AVAILABLE = False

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
        POJ keys are stored tone-stripped so they match the normalised
        input that comes through POJTokenizer.
        """
        import unicodedata
        from custom_tokenizers import POJTokenizer
        _poj_strip = POJTokenizer.strip_tone_marks
        norm = lambda s: unicodedata.normalize("NFC", s.strip())
        # For POJ sources, also strip tones so key == what the tokenizer emits
        poj_norm = lambda s: _poj_strip(norm(s))

        direct: Dict[str, str] = {}
        poj_to_mandarin: Dict[str, str] = {}
        mandarin_to_id: Dict[str, str] = {}

        for pair in dataset:
            src = pair.source
            tgt = pair.target

            if pair.script == "poj":
                direct[poj_norm(src)] = tgt
            elif pair.script in ("hanzi", "cjk"):
                direct[norm(src)] = tgt

        # Load raw pivot table for the two-hop lookups
        try:
            import json
            from pathlib import Path
            raw_path = Path(__file__).parent / "data" / "dataset.json"
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
            for item in raw.get("hokkien_mandarin_pivot", []):
                hok = poj_norm(item["hokkien_poj"])   # tone-stripped POJ key
                man = norm(item["mandarin"])
                ind = item["indonesian"]
                poj_to_mandarin[hok] = man
                mandarin_to_id[man] = ind
                direct[man] = ind                      # Mandarin → ID shortcut
        except Exception as e:
            logger.warning(f"Could not load pivot table: {e}")

        return cls(direct, poj_to_mandarin, mandarin_to_id)

    @staticmethod
    def _strip_tone_marks(text: str) -> str:
        """Strip POJ combining diacritics for normalised key lookup."""
        import unicodedata
        nfd = unicodedata.normalize("NFD", text)
        stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
        return unicodedata.normalize("NFC", stripped)

    def translate(self, text: str) -> str:
        import unicodedata
        # Normalise exactly as the tokenizer does for POJ input
        key_nfc = unicodedata.normalize("NFC", text.strip())
        key_stripped = self._strip_tone_marks(key_nfc)

        # 1. Direct hit — try both NFC and tone-stripped forms
        if key_stripped in self._direct:
            return self._direct[key_stripped]
        if key_nfc in self._direct:
            return self._direct[key_nfc]

        # 2. Two-hop: POJ (tone-stripped) → Mandarin → Indonesian
        if key_stripped in self._poj_to_mandarin:
            mandarin = self._poj_to_mandarin[key_stripped]
            if mandarin in self._mandarin_to_id:
                logger.debug(f"Two-hop: {key_stripped!r} → {mandarin!r}")
                return self._mandarin_to_id[mandarin]

        # 3. Case-insensitive partial match (Latin scripts only)
        key_lower = key_stripped.lower()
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
        Fine-tune NLLB menggunakan data kalimat lokal Kelompok 7.
        Versi Ringan: Murni menggunakan PyTorch Dataset tanpa dependensi library 'datasets' atau 'pyarrow'.
        """
        import torch
        from torch.utils.data import Dataset as TorchDataset, DataLoader
        from torch.optim import AdamW
        from transformers import get_scheduler

        self._ensure_loaded()

        # 1. Definisikan Custom Dataset berbasis PyTorch murni
        class HokkienTorchDataset(TorchDataset):
            def __init__(self, pairs, tokenizer, max_length=128):
                self.pairs = pairs
                self.tokenizer = tokenizer
                self.max_length = max_length

            def __len__(self):
                return len(self.pairs)

            def __getitem__(self, idx):
                pair = self.pairs[idx]
                # Tokenisasi Kalimat Sumber (Hokkien)
                inputs = self.tokenizer(
                    pair.source, 
                    max_length=self.max_length, 
                    truncation=True, 
                    padding="max_length", 
                    return_tensors="pt"
                )
                # Tokenisasi Kalimat Target (Indonesian) menggunakan parameter baru text_target
                labels = self.tokenizer(
                    text_target=pair.target, 
                    max_length=self.max_length, 
                    truncation=True, 
                    padding="max_length", 
                    return_tensors="pt"
                )

                labels["input_ids"][0][0] = self.tokenizer.convert_tokens_to_ids("ind_Latn")
                
                item = {key: val.squeeze(0) for key, val in inputs.items()}
                item["labels"] = labels["input_ids"].squeeze(0)
                return item

        # 2. Ambil data kalimat paralel asli dari objek HokkienDataset milikmu
        pairs = dataset.pairs
        torch_dataset = HokkienTorchDataset(pairs, self._tokenizer)
        train_loader = DataLoader(torch_dataset, batch_size=batch_size, shuffle=True)

        # 3. Siapkan Optimizer dan Perangkat Pelatihan
        optimizer = AdamW(self._model.parameters(), lr=lr)
        num_training_steps = epochs * len(train_loader)
        lr_scheduler = get_scheduler(
            "linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps
        )

        device = torch.device(self.device)
        self._model.to(device)
        self._model.train()

        print(f"[START] Memulai training dengan PyTorch Native Engine pada device: {self.device}...")
        
        # 4. Loop Training Jaringan Saraf Tiruan (Murni Manual & Aman)
        for epoch in range(epochs):
            total_loss = 0
            for step, batch in enumerate(train_loader):
                # Pindahkan data matriks ke CPU/GPU
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                # Forward pass
                outputs = self._model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                total_loss += loss.item()

                # Backward pass & Optimasi parameter
                loss.backward()
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

                if (step + 1) % 20 == 0 or step == len(train_loader) - 1:
                    print(f"  Epoch {epoch+1}/{epochs} | Step {step+1}/{len(train_loader)} | Loss: {loss.item():.4f}")

            avg_loss = total_loss / len(train_loader)
            print(f"[INFO] Selesai Epoch {epoch+1}! Rata-rata Loss: {avg_loss:.4f}")

        # 5. Simpan Model Fisik (.safetensors / config.json) ke direktori keluaran
        output_path = Path(output_dir)
        self.save(output_path)
        print(f"[SUCCESS] Pembelajaran AI NLLB selesai! Checkpoint tersimpan di {output_dir}")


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

    name options: 'nllb', 'two_hop', 'fallback', 'word_by_word', 'id_to_hok'
    """
    if name == "two_hop":
        hop1 = NLLBModel(src_lang="zho_Hant", tgt_lang="zho_Hans", **kwargs)
        hop2 = NLLBModel(src_lang="zho_Hans", tgt_lang="ind_Latn", **kwargs)
        return TwoHopModel(hop1, hop2)

    if name == "word_by_word":
        from dataset import DatasetLoader
        loader = DatasetLoader()
        dataset = loader.load()
        fallback = FallbackModel.from_dataset(dataset)
        vocab = loader.vocab_lookup()
        return WordByWordModel(fallback, vocab)

    if name == "id_to_hok":
        from dataset import DatasetLoader
        loader = DatasetLoader()
        rev_dataset = loader.load_reverse()
        rev_vocab = loader.reverse_vocab_lookup()
        return IndonesianToHokkienModel(rev_dataset, rev_vocab)

    registry = {
        "nllb": NLLBModel,
        "fallback": FallbackModel,
    }
    if name not in registry:
        raise ValueError(f"Unknown model '{name}'. Available: {list(registry) + ['two_hop', 'word_by_word', 'id_to_hok']}")
    return registry[name](**kwargs)


# ─────────────────────────────────────────────
# Word-by-word model
# ─────────────────────────────────────────────

class WordByWordModel(BaseModel):
    """
    Translates any sentence without requiring it to exist in the dataset.

    Strategy
    --------
    1. Try a full-sentence lookup via the inner FallbackModel first — if
       the whole phrase is in the dataset, return it immediately (better quality).
    2. Otherwise, split the (tone-stripped, normalised) sentence into individual
       tokens and look each one up in the vocabulary table.
    3. Punctuation tokens are passed through as-is.
    4. Unknown tokens are marked [?token] so the user can see what was missed.

    The result is a word-for-word Indonesian rendering joined with spaces.
    It is intentionally literal — word order follows the Hokkien source —
    which is useful for learning and debugging but not fluent prose.

    Parameters
    ----------
    fallback : FallbackModel
        Used for full-sentence lookup (step 1).
    vocab_lookup : dict[str, str]
        Raw {word: indonesian} table from the vocabulary block.
        Tone marks are stripped at build time so keys match POJTokenizer output.
    """

    PUNCT = set(".,!?;:()[]{}\"'，。！？、；：「」『』【】…—")

    def __init__(self, fallback: "FallbackModel", vocab_lookup: Dict[str, str],
                 disambiguator=None):
        self._fallback = fallback
        self._vocab: Dict[str, str] = {}
        for raw_key, val in vocab_lookup.items():
            stripped = self._strip(raw_key)
            if stripped not in self._vocab:
                self._vocab[stripped] = val
            # Also keep original (Hanzi has no tone marks to strip)
            if raw_key not in self._vocab:
                self._vocab[raw_key] = val

        # Context-aware disambiguator (optional; degrades gracefully if absent)
        self._disambiguator = disambiguator

    @staticmethod
    def _strip(text: str) -> str:
        """Strip POJ combining tone diacritics and lowercase."""
        import unicodedata
        nfd = unicodedata.normalize("NFD", text.strip())
        stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
        return unicodedata.normalize("NFC", stripped).lower()

    # ── Public API ───────────────────────────

    def translate(self, text: str) -> str:
        result, _ = self.translate_with_breakdown(text)
        return result

    def translate_with_breakdown(self, text: str) -> "tuple[str, list[tuple[str, str]]]":
        """
        Returns (full_translation, breakdown).

        breakdown is a list of (source_token, indonesian) pairs, e.g.:
            [("goa", "saya"), ("beh", "mau"), ("khi", "pergi")]

        If a full-sentence hit is found, breakdown is [] (whole phrase matched).
        Context-aware disambiguation is applied for ambiguous tokens when a
        ContextDisambiguator is attached.
        """
        # Step 1: full-sentence lookup
        sentence_result = self._fallback.translate(text)
        if not sentence_result.startswith("[?]"):
            return sentence_result, []

        # Step 2: word-by-word via vocabulary
        from custom_tokenizers import POJTokenizer
        tokenizer = POJTokenizer()
        tokens = tokenizer.tokenize(text)
        # Pre-strip all tokens for lookup / context matching
        stripped_tokens = [self._strip(t) for t in tokens]

        breakdown: list = []
        translated_parts: list = []

        for idx, tok in enumerate(tokens):
            if tok in self.PUNCT:
                breakdown.append((tok, tok))
                translated_parts.append(tok)
                continue

            key = self._strip(tok)

            # ── Context-aware disambiguation ──────────────────────────────
            indo = None
            if self._disambiguator is not None and self._disambiguator.is_ambiguous(key):
                indo = self._disambiguator.disambiguate(key, stripped_tokens, idx)

            # ── Plain vocab fallback ──────────────────────────────────────
            if indo is None:
                if key in self._vocab:
                    indo = self._vocab[key]
                else:
                    indo = next(
                        (v for k, v in self._vocab.items() if k == key),
                        f"[?{tok}]"
                    )

            breakdown.append((tok, indo))
            translated_parts.append(indo)

        import re
        result = " ".join(translated_parts)
        result = re.sub(r'\s+([.,!?;:])', r'\1', result)
        return result, breakdown

    def batch_translate(self, texts: list) -> list:
        return [self.translate(t) for t in texts]

    def vocab_size(self) -> int:
        return len(self._vocab)


# ─────────────────────────────────────────────
# Indonesian → Hokkien (POJ) model
# ─────────────────────────────────────────────

class IndonesianToHokkienModel(BaseModel):
    """
    Translates Indonesian text into Hokkien POJ romanization.

    Strategy (mirrors WordByWordModel in reverse)
    -----------------------------------------------
    1. Normalise the input (lowercase, strip punctuation edges).
    2. Try a full-sentence reverse lookup — if the Indonesian phrase is
       stored verbatim in the dataset, return the POJ immediately.
    3. Otherwise tokenize the Indonesian input on whitespace, then look
       each token up in the reverse vocabulary table.
       Multi-word Indonesian entries (e.g. "di mana", "tidak ada") are
       tried as bigrams/trigrams before falling back to single tokens.
    4. Unknown tokens are marked [?token].

    Output is always POJ without tone marks for readability.  Users who
    need tone marks can add them manually or enable the NLLB backend.

    Parameters
    ----------
    reverse_dataset : HokkienDataset
        Pairs with Indonesian source and POJ target (from DatasetLoader.load_reverse()).
    reverse_vocab : dict[str, str]
        {indonesian_word_or_phrase: poj} built from the vocabulary block.
    """

    PUNCT_STRIP = str.maketrans("", "", ".,!?;:()[]{}\"'，。！？、；：「」『』【】…—")
    PUNCT_RE_INLINE = None   # built lazily

    def __init__(self, reverse_dataset, reverse_vocab: Dict[str, str],
                 disambiguator=None):
        import unicodedata

        # ── Full-sentence table (Indonesian → POJ) ───────────────────────────
        self._sentences: Dict[str, str] = {}
        # Prefer POJ targets; skip :hanzi tagged pairs
        import re as _re
        _punct_end = _re.compile(r'[.,!?;:]+$')
        for pair in reverse_dataset:
            if ":hanzi" in pair.domain:
                continue
            # Index both with and without trailing punctuation so
            # "Terima kasih." matches input "terima kasih"
            key_full = pair.source.strip().lower()
            key_bare = _punct_end.sub("", key_full).strip()
            for key in (key_full, key_bare):
                if key not in self._sentences:
                    self._sentences[key] = pair.target

        # ── Vocabulary table (Indonesian word/phrase → POJ) ──────────────────
        # Store multi-word keys too so "di mana" beats "di" + "mana" separately
        self._vocab: Dict[str, str] = {
            k.lower(): v for k, v in reverse_vocab.items()
        }

        # ── Disambiguator (used for POJ→ID direction only; stored for future use) ─
        self._disambiguator = disambiguator

    @staticmethod
    def _normalise(text: str) -> str:
        import unicodedata
        text = unicodedata.normalize("NFC", text.strip())
        return text.lower()

    # ── Public API ───────────────────────────

    def translate(self, text: str) -> str:
        result, _ = self.translate_with_breakdown(text)
        return result

    def translate_with_breakdown(self, text: str) -> "tuple[str, list[tuple[str, str]]]":
        """
        Returns (poj_translation, breakdown).
        breakdown: list of (indonesian_token, poj) pairs.
        Empty breakdown means a full-sentence match was used.
        """
        key = self._normalise(text)

        # Step 1: full-sentence lookup
        # Try exact match and a punctuation-stripped version
        stripped_key = key.translate(self.PUNCT_STRIP)
        for candidate in (key, stripped_key):
            if candidate in self._sentences:
                return self._sentences[candidate], []

        # Step 2: word-by-word with multi-word lookahead
        tokens = key.translate(self.PUNCT_STRIP).split()
        breakdown: list = []
        poj_parts: list = []
        i = 0

        while i < len(tokens):
            # Try trigram first, then bigram, then unigram
            matched = False
            for n in (3, 2, 1):
                if i + n > len(tokens):
                    continue
                phrase = " ".join(tokens[i:i + n])
                if phrase in self._vocab:
                    poj = self._vocab[phrase]
                    breakdown.append((phrase, poj))
                    poj_parts.append(poj)
                    i += n
                    matched = True
                    break
            if not matched:
                tok = tokens[i]
                breakdown.append((tok, f"[?{tok}]"))
                poj_parts.append(f"[?{tok}]")
                i += 1

        result = " ".join(poj_parts)
        return result, breakdown

    def batch_translate(self, texts: list) -> list:
        return [self.translate(t) for t in texts]

    def sentence_table_size(self) -> int:
        return len(self._sentences)

    def vocab_size(self) -> int:
        return len(self._vocab)
