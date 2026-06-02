"""
translate.py
------------
Interactive CLI for bidirectional Hokkien ↔ Indonesian translation.

Usage
-----
    python translate.py                              # Hokkien→ID, word-by-word, interactive
    python translate.py --direction id_to_hok        # Indonesian→Hokkien, interactive
    python translate.py --model fallback             # full-sentence dict only (hok→id)
    python translate.py --model nllb                 # NLLB neural model
    python translate.py --model two_hop              # Hokkien→Mandarin→Indonesian
    python translate.py --script hanzi               # Hanzi tokenizer (hok→id only)
    python translate.py --text "Goa beh khi"         # single-shot
    python translate.py --direction id_to_hok --text "Saya mau pergi"
    python translate.py --batch sentences.txt        # batch from file
    python translate.py --no-breakdown               # hide per-word breakdown

Direction choices : hok_to_id (default), id_to_hok
Model choices     : word_by_word (default), fallback, nllb, two_hop
Script choices    : poj (default), hanzi, cjk
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dataset import DatasetLoader
from custom_tokenizers import get_tokenizer
from models import (
    FallbackModel, WordByWordModel, IndonesianToHokkienModel, get_model
)


# ─────────────────────────────────────────────
# Banners
# ─────────────────────────────────────────────

BANNER_HOK_TO_ID = """
╔══════════════════════════════════════════════════════════╗
║   Hokkien → Indonesian Translator  v2.1                  ║
║   Input: POJ (tanda nada opsional), Hanzi, atau CJK      ║
║   Ketik 'keluar' / 'quit' untuk berhenti                 ║
╚══════════════════════════════════════════════════════════╝"""

BANNER_ID_TO_HOK = """
╔══════════════════════════════════════════════════════════╗
║   Indonesian → Hokkien (POJ) Translator  v2.1            ║
║   Input: kata atau kalimat bahasa Indonesia              ║
║   Ketik 'keluar' / 'quit' untuk berhenti                 ║
╚══════════════════════════════════════════════════════════╝"""

QUIT_WORDS = {"quit", "keluar", "exit", "q", ":q"}


# ─────────────────────────────────────────────
# Model builders
# ─────────────────────────────────────────────

def _build_disambiguator(raw_vocab_block):
    """Construct a ContextDisambiguator from the raw vocabulary block."""
    try:
        from disambiguator import ContextDisambiguator
        return ContextDisambiguator.from_vocab_block(raw_vocab_block)
    except Exception as e:
        print(f"[WARN] Could not load disambiguator: {e}. Falling back to first-match vocab.")
        return None


def build_word_by_word() -> WordByWordModel:
    loader = DatasetLoader()
    dataset = loader.load()
    fallback = FallbackModel.from_dataset(dataset)
    vocab = loader.vocab_lookup()
    raw = loader._raw()
    disambiguator = _build_disambiguator(raw.get("vocabulary", {}))
    return WordByWordModel(fallback, vocab, disambiguator=disambiguator)


def build_fallback() -> FallbackModel:
    loader = DatasetLoader()
    dataset = loader.load()
    return FallbackModel.from_dataset(dataset)


def build_id_to_hok() -> IndonesianToHokkienModel:
    loader = DatasetLoader()
    rev_dataset = loader.load_reverse()
    rev_vocab = loader.reverse_vocab_lookup()
    return IndonesianToHokkienModel(rev_dataset, rev_vocab)


# ─────────────────────────────────────────────
# Translation core
# ─────────────────────────────────────────────

def run_translation(text: str, model, tokenizer, direction: str):
    """
    Returns (normalised_input, result, breakdown).

    For id_to_hok: tokenizer is not applied (Indonesian is space-tokenised
    internally by IndonesianToHokkienModel), but we still pass it through
    for any normalisation the tokenizer does.
    breakdown is a list of (token, translation) pairs; empty = full match.
    """
    if direction == "id_to_hok":
        if isinstance(model, IndonesianToHokkienModel):
            result, breakdown = model.translate_with_breakdown(text)
        else:
            result = model.translate(text)
            breakdown = []
        return text, result, breakdown

    # hok_to_id path
    tokens = tokenizer.tokenize(text)
    normalised = tokenizer.detokenize(tokens)
    if isinstance(model, WordByWordModel):
        result, breakdown = model.translate_with_breakdown(normalised)
    else:
        result = model.translate(normalised)
        breakdown = []
    return normalised, result, breakdown


# ─────────────────────────────────────────────
# Output formatting
# ─────────────────────────────────────────────

def _breakdown_str(breakdown: list, direction: str) -> str:
    if direction == "id_to_hok":
        arrow = "→ POJ:"
    else:
        arrow = "→ ID:"
    parts = "  +  ".join(f"{src} → {tgt}" for src, tgt in breakdown)
    return f"  📖  {parts}"


def print_result(source: str, normalised: str, result: str,
                 breakdown: list, elapsed: float,
                 show_breakdown: bool, direction: str):
    print()
    src_label = "🇮🇩" if direction == "id_to_hok" else "🏮"
    tgt_label = "🏮" if direction == "id_to_hok" else "🇮🇩"
    print(f"  {src_label}  {source}")
    if normalised.strip() != source.strip() and direction != "id_to_hok":
        print(f"  🔤  {normalised}  (normalised)")
    if breakdown and show_breakdown:
        print(_breakdown_str(breakdown, direction))
    print(f"  {tgt_label}  {result}")
    print(f"  ⏱   {elapsed*1000:.1f} ms")
    print()


# ─────────────────────────────────────────────
# Modes
# ─────────────────────────────────────────────

def interactive_mode(model, tokenizer, direction: str, show_breakdown: bool):
    if direction == "id_to_hok":
        print(BANNER_ID_TO_HOK)
        print(f"\n  Model : {model.__class__.__name__}")
        print(f"\n  Contoh / examples:")
        print("    saya mau pergi")
        print("    terima kasih")
        print("    apa kabar?")
        print("    saya mencintaimu")
        prompt = "Indonesia > "
    else:
        print(BANNER_HOK_TO_ID)
        print(f"\n  Model    : {model.__class__.__name__}")
        print(f"  Tokenizer: {tokenizer.__class__.__name__}")
        print(f"\n  Contoh / examples:")
        print("    Goa beh khi chhi-kheh   (no tones needed)")
        print("    Li u peng-iu bo")
        print("    你好嗎？  (Hanzi mode with --script hanzi)")
        prompt = "Hokkien  > "

    print()

    while True:
        try:
            text = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSelamat tinggal! 再見!")
            break
        if not text:
            continue
        if text.lower() in QUIT_WORDS:
            print("Selamat tinggal! 再見!")
            break

        t0 = time.perf_counter()
        normalised, result, breakdown = run_translation(text, model, tokenizer, direction)
        elapsed = time.perf_counter() - t0
        print_result(text, normalised, result, breakdown, elapsed, show_breakdown, direction)


def single_shot_mode(text: str, model, tokenizer, direction: str, show_breakdown: bool):
    t0 = time.perf_counter()
    normalised, result, breakdown = run_translation(text, model, tokenizer, direction)
    elapsed = time.perf_counter() - t0
    print_result(text, normalised, result, breakdown, elapsed, show_breakdown, direction)


def batch_mode(filepath: str, model, tokenizer, direction: str):
    path = Path(filepath)
    if not path.exists():
        print(f"[ERROR] File not found: {filepath}", file=sys.stderr)
        sys.exit(1)

    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    arrow = "→ Hokkien" if direction == "id_to_hok" else "→ Indonesian"
    print(f"\nBatch translating {len(lines)} lines ({arrow}) from '{path.name}'\n")
    print(f"{'#':<4}  {'Source':<38}  {'Translation'}")
    print("─" * 82)

    for i, line in enumerate(lines, 1):
        t0 = time.perf_counter()
        normalised, result, breakdown = run_translation(line, model, tokenizer, direction)
        elapsed = time.perf_counter() - t0
        print(f"{i:<4}  {line:<38}  {result}  ({elapsed*1000:.0f}ms)")

    print("─" * 82)
    print(f"\nSelesai. {len(lines)} kalimat diterjemahkan.\n")


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Hokkien ↔ Indonesian Bidirectional Translator",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--direction", "-d",
        choices=["hok_to_id", "id_to_hok"],
        default="hok_to_id",
        help=(
            "Translation direction:\n"
            "  hok_to_id  – Hokkien → Indonesian (default)\n"
            "  id_to_hok  – Indonesian → Hokkien (POJ)"
        ),
    )
    parser.add_argument(
        "--model", "-m",
        choices=["word_by_word", "fallback", "nllb", "two_hop"],
        default=None,
        help=(
            "Translation backend (hok_to_id only):\n"
            "  word_by_word  – per-token vocabulary lookup (default)\n"
            "  fallback      – full-sentence dictionary only\n"
            "  nllb          – NLLB-200 neural model (requires transformers)\n"
            "  two_hop       – Hokkien→Mandarin→Indonesian (requires transformers)\n"
            "(id_to_hok always uses the built-in reverse model)"
        ),
    )
    parser.add_argument(
        "--script", "-s",
        choices=["poj", "hanzi", "cjk"],
        default="poj",
        help=(
            "Input tokenizer for hok_to_id:\n"
            "  poj    – Pe̍h-ōe-jī romanization, tones optional (default)\n"
            "  hanzi  – Traditional Chinese characters\n"
            "  cjk    – Mixed CJK (pivot path)"
        ),
    )
    parser.add_argument(
        "--text", "-t",
        default=None,
        help="Translate a single sentence and exit.",
    )
    parser.add_argument(
        "--batch", "-b",
        default=None,
        metavar="FILE",
        help="Translate all lines in FILE and exit.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for neural models: cpu | cuda | mps (default: cpu)",
    )
    parser.add_argument(
        "--no-breakdown",
        action="store_true",
        default=False,
        help="Hide the per-word breakdown line in output.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    show_breakdown = not args.no_breakdown
    direction = args.direction

    # ── Build tokenizer (used for hok_to_id only) ─────────────────────────
    tokenizer = get_tokenizer(args.script)

    # ── Build model ───────────────────────────────────────────────────────
    if direction == "id_to_hok":
        if args.model == "nllb":
            print(f"[INFO] Loading {args.model} model (this may take a moment)…")
            checkpoint_path = "./checkpoints/nllb_taiwanese"
            
            if Path(checkpoint_path).exists():
                # Memuat model NLLB hasil training dengan arah bahasa Indonesia -> Hokkien
                model = get_model(
                    "nllb", 
                    checkpoint=checkpoint_path, 
                    src_lang="ind_Latn", 
                    tgt_lang="min_Latn", 
                    device="cpu"
                )
            else:
                print("[WARN] Checkpoint fine-tuned tidak ditemukan! Menggunakan pre-trained base.")
                model = get_model("nllb", src_lang="ind_Latn", tgt_lang="min_Latn", device="cpu")
        else:
            # Jika tidak memilih nllb, otomatis pakai kamus balik bawaan kelompokmu
            if args.model and args.model != "word_by_word":
                print(f"[WARN] --model {args.model} is not supported for id_to_hok; falling back to built-in reverse model.")
            model = build_id_to_hok()
            print(f"[INFO] IndonesianToHokkienModel — "
                  f"{model.sentence_table_size()} sentence entries, "
                  f"{model.vocab_size()} vocab entries.")
    else:
        # hok_to_id
        chosen = args.model or "word_by_word"
        if chosen == "word_by_word":
            model = build_word_by_word()
            print(f"[INFO] WordByWordModel — vocab: {model.vocab_size()} entries, "
                  f"sentence table: {len(model._fallback)} entries.")
        elif chosen == "fallback":
            model = build_fallback()
            stats = model.stats()
            print(f"[INFO] FallbackModel — "
                  f"{stats['direct_entries']} direct entries, "
                  f"{stats['pivot_poj_to_mandarin']} pivot (POJ→Mandarin), "
                  f"{stats['pivot_mandarin_to_id']} pivot (Mandarin→ID).")
        else:
            print(f"[INFO] Loading {args.model} model (this may take a moment)…")

            if chosen == "nllb":
                checkpoint_path = "./checkpoints/nllb_taiwanese"
                if Path(checkpoint_path).exists():
                    model = get_model(chosen, checkpoint=checkpoint_path, device="cpu")
                else:
                    print("[WARN] Checkpoint fine-tuned tidak ditemukan! Menggunakan pre-trained base.")
                    model = get_model(chosen, device="cpu")
            else:
                model = get_model(chosen, device=args.device)

    # ── Dispatch ──────────────────────────────────────────────────────────
    if args.text:
        single_shot_mode(args.text, model, tokenizer, direction, show_breakdown)
    elif args.batch:
        batch_mode(args.batch, model, tokenizer, direction)
    else:
        interactive_mode(model, tokenizer, direction, show_breakdown)


if __name__ == "__main__":
    main()
