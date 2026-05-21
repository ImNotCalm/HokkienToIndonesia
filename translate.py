"""
translate.py
------------
Interactive CLI for Hokkien → Indonesian translation.

Usage
-----
    python translate.py                            # interactive, word-by-word model
    python translate.py --model fallback           # full-sentence dictionary only
    python translate.py --model word_by_word       # word-by-word (default)
    python translate.py --model nllb               # NLLB neural model
    python translate.py --model two_hop            # Hokkien → Mandarin → Indonesian
    python translate.py --script hanzi             # switch tokenizer to Hanzi
    python translate.py --text "Goa beh khi"       # single-shot, no prompt
    python translate.py --batch sentences.txt      # translate a file line by line
    python translate.py --no-breakdown             # hide per-word breakdown

Script choices : poj (default), hanzi, cjk
Model choices  : word_by_word (default), fallback, nllb, two_hop
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dataset import DatasetLoader
from tokenizers import get_tokenizer
from models import FallbackModel, WordByWordModel, get_model


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════════════════╗
║   Hokkien → Indonesian Translator  v2.0                  ║
║   Mendukung: POJ (tanpa nada), Hanzi (漢字), CJK pivot   ║
║   Terjemahan per-kata — kalimat bebas didukung           ║
║   Ketik 'keluar' atau 'quit' untuk berhenti              ║
╚══════════════════════════════════════════════════════════╝
"""

QUIT_WORDS = {"quit", "keluar", "exit", "q", ":q"}


def build_word_by_word() -> WordByWordModel:
    loader = DatasetLoader()
    dataset = loader.load()
    fallback = FallbackModel.from_dataset(dataset)
    vocab = loader.vocab_lookup()
    return WordByWordModel(fallback, vocab)


def build_fallback() -> FallbackModel:
    loader = DatasetLoader()
    dataset = loader.load()
    return FallbackModel.from_dataset(dataset)


# ─────────────────────────────────────────────
# Translation core
# ─────────────────────────────────────────────

def run_translation(text: str, model, tokenizer):
    """
    Tokenize and translate text.

    Returns (normalised_input, result, breakdown)
    where breakdown is a list of (token, indonesian) pairs — only populated
    when model is WordByWordModel and a word-by-word path was taken.
    """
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

def print_result(source: str, normalised: str, result: str,
                 breakdown: list, elapsed: float, show_breakdown: bool):
    print()
    print(f"  📥  {source}")
    if normalised.strip() != source.strip():
        print(f"  🔤  {normalised}  (normalised)")

    if breakdown and show_breakdown:
        # Build a compact word→translation table
        pairs_str = "  +  ".join(f"{tok} → {indo}" for tok, indo in breakdown)
        print(f"  📖  {pairs_str}")

    print(f"  📤  {result}")
    print(f"  ⏱   {elapsed*1000:.1f} ms")
    print()


# ─────────────────────────────────────────────
# Modes
# ─────────────────────────────────────────────

def interactive_mode(model, tokenizer, show_breakdown: bool):
    print(BANNER)
    print(f"  Model    : {model.__class__.__name__}")
    print(f"  Tokenizer: {tokenizer.__class__.__name__}")
    print()
    print("  Contoh input / example inputs:")
    print("    POJ (no tones)  →  Goa beh khi chhi-kheh")
    print("    POJ (tones ok)  →  Góa beh khì")
    print("    Hanzi           →  你好嗎？")
    print("    CJK pivot       →  謝謝。")
    print()

    while True:
        try:
            text = input("Hokkien > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSelamat tinggal! 再見!")
            break

        if not text:
            continue
        if text.lower() in QUIT_WORDS:
            print("Selamat tinggal! 再見!")
            break

        t0 = time.perf_counter()
        normalised, result, breakdown = run_translation(text, model, tokenizer)
        elapsed = time.perf_counter() - t0
        print_result(text, normalised, result, breakdown, elapsed, show_breakdown)


def single_shot_mode(text: str, model, tokenizer, show_breakdown: bool):
    t0 = time.perf_counter()
    normalised, result, breakdown = run_translation(text, model, tokenizer)
    elapsed = time.perf_counter() - t0
    print_result(text, normalised, result, breakdown, elapsed, show_breakdown)


def batch_mode(filepath: str, model, tokenizer):
    path = Path(filepath)
    if not path.exists():
        print(f"[ERROR] File not found: {filepath}", file=sys.stderr)
        sys.exit(1)

    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"\nBatch translating {len(lines)} sentences from '{path.name}'\n")
    print(f"{'#':<4}  {'Source':<38}  {'Translation'}")
    print("─" * 82)

    for i, line in enumerate(lines, 1):
        t0 = time.perf_counter()
        normalised, result, breakdown = run_translation(line, model, tokenizer)
        elapsed = time.perf_counter() - t0
        print(f"{i:<4}  {line:<38}  {result}  ({elapsed*1000:.0f}ms)")

    print("─" * 82)
    print(f"\nSelesai. {len(lines)} kalimat diterjemahkan.\n")


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Hokkien → Indonesian Translator",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--model", "-m",
        choices=["word_by_word", "fallback", "nllb", "two_hop"],
        default="word_by_word",
        help=(
            "Translation backend:\n"
            "  word_by_word  – per-token vocabulary lookup, any sentence (default)\n"
            "  fallback      – full-sentence dictionary only\n"
            "  nllb          – NLLB-200 neural model (requires transformers)\n"
            "  two_hop       – Hokkien→Mandarin→Indonesian (requires transformers)"
        ),
    )
    parser.add_argument(
        "--script", "-s",
        choices=["poj", "hanzi", "cjk"],
        default="poj",
        help=(
            "Input script / tokenizer:\n"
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

    # ── Build tokenizer ───────────────────────
    tokenizer = get_tokenizer(args.script)

    # ── Build model ───────────────────────────
    if args.model == "word_by_word":
        model = build_word_by_word()
        print(f"[INFO] WordByWordModel — vocab: {model.vocab_size()} entries, "
              f"sentence table: {len(model._fallback)} entries.")

    elif args.model == "fallback":
        model = build_fallback()
        stats = model.stats()
        print(f"[INFO] FallbackModel — "
              f"{stats['direct_entries']} direct entries, "
              f"{stats['pivot_poj_to_mandarin']} pivot (POJ→Mandarin), "
              f"{stats['pivot_mandarin_to_id']} pivot (Mandarin→ID).")

    else:
        print(f"[INFO] Loading {args.model} model (this may take a moment)…")
        model = get_model(args.model, device=args.device)

    # ── Dispatch ──────────────────────────────
    if args.text:
        single_shot_mode(args.text, model, tokenizer, show_breakdown)
    elif args.batch:
        batch_mode(args.batch, model, tokenizer)
    else:
        interactive_mode(model, tokenizer, show_breakdown)


if __name__ == "__main__":
    main()
