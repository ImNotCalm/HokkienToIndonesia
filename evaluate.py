"""
evaluate.py
-----------
Mengevaluasi dan membandingkan skor BLEU antara WordByWordModel (Kamus)
dengan NLLBModel (Neural AI) secara adil pada Test Set yang sama.
"""

import json
from pathlib import Path
import sacrebleu

from dataset import DatasetLoader
from models import WordByWordModel, FallbackModel, NLLBModel

def run_evaluation():
    print("[INFO] Memulai proses evaluasi komparatif...")
    
    # 1. Muat dataset kalimat dan pisahkan secara valid (90% Train, 10% Test)
    dataset_path = Path(__file__).parent / "data" / "dataset.json"
    loader = DatasetLoader(dataset_path)
    dataset = loader.load()
    sentence_dataset = dataset.sentences_only()
    
    train_dataset, test_dataset = sentence_dataset.split(val_ratio=0.1, seed=42)
    references = [pair.target for pair in test_dataset.pairs]
    
    # =========================================================================
    # JALUR 1: EVALUASI BASELINE (WORD-BY-WORD / DICTIONARY)
    # =========================================================================
    print("\n[INFO] Menguji Jalur 1: WordByWordModel (Baseline Kamus)...")
    fallback = FallbackModel.from_dataset(train_dataset)
    vocab_lookup = loader.vocab_lookup()
    model_kamus = WordByWordModel(fallback, vocab_lookup)
    
    pred_kamus = [model_kamus.translate(pair.source) for pair in test_dataset.pairs]
    bleu_kamus = sacrebleu.corpus_bleu(pred_kamus, [references])
    
    # =========================================================================
    # JALUR 2: EVALUASI UTAMA (NEURAL MACHINE TRANSLATION / AI NLLB)
    # =========================================================================
    print("\n[INFO] Menguji Jalur 2: NLLB-200 Fine-Tuned (Neural AI)...")
    checkpoint_dir = "./checkpoints/nllb_taiwanese"
    
    if Path(checkpoint_dir).exists():
        # Karena sebelumnya instalasi CUDA rewel, kita pakai device="cpu" agar aman dan pasti jalan!
        model_ai = NLLBModel(src_lang="min_Latn", tgt_lang="ind_Latn", checkpoint=checkpoint_dir, device="cpu")
        pred_ai = [model_ai.translate(pair.source) for pair in test_dataset.pairs]
        bleu_ai = sacrebleu.corpus_bleu(pred_ai, [references])
        ai_score_str = f"{bleu_ai.score:.2f}"
    else:
        ai_score_str = "Belum di-training (Jalankan train_nllb.py dulu!)"

    # =========================================================================
    # CETAK TABEL HASIL UNTUK JURNAL/PAPER
    # =========================================================================
    print("\n" + "="*55)
    print("   TABEL KOMPARASI TRANSLASI (UNTUK BAB IV PAPER)   ")
    print("="*55)
    print(f" JALUR MODEL                     | BLEU SCORE  ")
    print("-" * 55)
    print(f" 1. WordByWord (Rule/Kamus Base) | {bleu_kamus.score:.2f}")
    print(f" 2. NLLB-200 Fine-Tuned (Neural) | {ai_score_str}")
    print("="*55)

if __name__ == "__main__":
    run_evaluation()