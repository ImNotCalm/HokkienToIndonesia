"""
translate.py
------------
Interactive CLI for Hokkien → Indonesian translation.

Usage
-----
    python translate.py                          # interactive mode, fallback model
    python translate.py --model nllb             # use NLLB neural model
    python translate.py --model two_hop          # Hokkien → Mandarin → Indonesian
    python translate.py --script hanzi           # switch input script to Hanzi
    python translate.py --text "Lí hó bô?"      # single-shot, no prompt
    python translate.py --batch sentences.txt    # translate a file line by line

Script choices : poj (default), hanzi, cjk
Model choices  : fallback (default), nllb, two_hop
"""

import argparse
import sys
import time
from pathlib import Path

# ── Make sure sibling modules are importable ─────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from dataset import DatasetLoader
from tokenizers import get_tokenizer
from models import FallbackModel, get_model


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════════════╗
║   Hokkien → Indonesian Translator  v1.1              ║
║   Mendukung: POJ romanisasi, Hanzi (漢字), CJK pivot ║
║   Ketik 'keluar' atau 'quit' untuk berhenti          ║
╚══════════════════════════════════════════════════════╝
"""

QUIT_WORDS = {"quit", "keluar", "exit", "q", ":q"}


def build_fallback() -> FallbackModel:
    """
    Load the full dataset and build a FallbackModel with all three lookup
    tables: direct POJ, direct Hanzi/CJK, and the two-hop pivot path.
    No script filtering — the model handles routing internally.
    """
    loader = DatasetLoader()
    dataset = loader.load()
    return FallbackModel.from_dataset(dataset)


def run_translation(text: str, model, tokenizer) -> str:
    """Tokenize → translate → return result string."""
    tokens = tokenizer.tokenize(text)
    # Models expect a plain string; pass the normalised/reconstructed form
    normalised = tokenizer.detokenize(tokens)
    return model.translate(normalised)


def print_result(source: str, result: str, elapsed: float):
    print(f"\n  📥  {source}")
    print(f"  📤  {result}")
    print(f"  ⏱   {elapsed*1000:.1f} ms\n")


# ─────────────────────────────────────────────
# Modes
# ─────────────────────────────────────────────

def interactive_mode(model, tokenizer):
    print(BANNER)
    print(f"  Model    : {model.__class__.__name__}")
    print(f"  Tokenizer: {tokenizer.__class__.__name__}")
    print(f"  Input contoh / examples:")
    print(f"    POJ   → Lí hó bô?")
    print(f"    Hanzi → 你好嗎？")
    print(f"    CJK   → 你好嗎？ (pivot path)\n")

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
        result = run_translation(text, model, tokenizer)
        elapsed = time.perf_counter() - t0
        print_result(text, result, elapsed)


def single_shot_mode(text: str, model, tokenizer):
    t0 = time.perf_counter()
    result = run_translation(text, model, tokenizer)
    elapsed = time.perf_counter() - t0
    print_result(text, result, elapsed)


def batch_mode(filepath: str, model, tokenizer):
    path = Path(filepath)
    if not path.exists():
        print(f"[ERROR] File not found: {filepath}", file=sys.stderr)
        sys.exit(1)

    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"\nBatch translating {len(lines)} sentences from '{path.name}'\n")
    print(f"{'#':<4}  {'Source':<40}  {'Translation'}")
    print("─" * 80)

    for i, line in enumerate(lines, 1):
        t0 = time.perf_counter()
        result = run_translation(line, model, tokenizer)
        elapsed = time.perf_counter() - t0
        print(f"{i:<4}  {line:<40}  {result}  ({elapsed*1000:.0f}ms)")

    print("─" * 80)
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
        choices=["fallback", "nllb", "two_hop"],
        default="fallback",
        help=(
            "Translation backend:\n"
            "  fallback  – dictionary lookup (no GPU, instant)\n"
            "  nllb      – NLLB-200 neural model (requires transformers)\n"
            "  two_hop   – Hokkien→Mandarin→Indonesian chain (requires transformers)"
        ),
    )
    parser.add_argument(
        "--script", "-s",
        choices=["poj", "hanzi", "cjk"],
        default="poj",
        help=(
            "Input script / tokenizer:\n"
            "  poj    – Pe̍h-ōe-jī romanization (default)\n"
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
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Build tokenizer ───────────────────────
    tokenizer = get_tokenizer(args.script)

    # ── Build model ───────────────────────────
    if args.model == "fallback":
        model = build_fallback()
        stats = model.stats()
        print(f"[INFO] Fallback model loaded — "
              f"{stats['direct_entries']} direct entries, "
              f"{stats['pivot_poj_to_mandarin']} pivot (POJ→Mandarin), "
              f"{stats['pivot_mandarin_to_id']} pivot (Mandarin→ID).")
    else:
        print(f"[INFO] Loading {args.model} model (this may take a moment)…")
        model = get_model(args.model, device=args.device)

    # ── Dispatch to the right mode ────────────
    if args.text:
        single_shot_mode(args.text, model, tokenizer)
    elif args.batch:
        batch_mode(args.batch, model, tokenizer)
    else:
        interactive_mode(model, tokenizer)


if __name__ == "__main__":
    main()
