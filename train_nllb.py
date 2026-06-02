"""
train_nllb.py
-------------
Skrip untuk mengeksekusi proses fine-tuning model neural NLLB-200
menggunakan dataset kalimat lokal milik Kelompok 7.
"""

import sys
from pathlib import Path

# Memastikan modul lokal bisa di-import dengan aman
sys.path.insert(0, str(Path(__file__).parent))

from dataset import DatasetLoader
from models import NLLBModel

def main():
    print("=" * 60)
    print("[INFO] MEMULAI PIPELINE TRAINING NEURAL MACHINE TRANSLATION")
    print("=" * 60)
    
    # 1. Memuat dataset kalimat paralel (bukan kosakata tunggal)
    loader = DatasetLoader()
    dataset = loader.load()
    sentence_dataset = dataset.sentences_only()
    
    print(f"[INFO] Jumlah data kalimat orisinal untuk latihan NMT: {len(sentence_dataset)} kalimat.")
    
    # 2. Inisialisasi arsitektur NLLB model asli menggunakan CPU
    # Pembatasan anggaran token (max_new_tokens) disesuaikan bawaan model.py
    print("[INFO] Mengunduh pre-trained checkpoint dari HuggingFace (facebook/nllb-200-distilled-600M)...")
    nllb_estimator = NLLBModel(
        src_lang="min_Latn", # Kode bahasa untuk Hokkien Latin (POJ)
        tgt_lang="ind_Latn", # Kode bahasa untuk Bahasa Indonesia
        device="cpu",        # Ubah ke "cuda" jika laptopmu punya GPU Nvidia
        max_new_tokens=128
    )
    
    # 3. Menjalankan fungsi fine-tuning bawaan berkas models.py kelompokmu
    output_directory = "./checkpoints/nllb_taiwanese"
    print(f"[INFO] Memulai proses iterasi (Training) sebanyak 3 Epochs...")
    print(f"[INFO] Batch size diatur kecil (4) agar menghemat RAM laptopmu.")
    print("-" * 60)
    
    try:
        nllb_estimator.fine_tune(
            dataset=sentence_dataset,
            epochs=3,
            batch_size=4,
            lr=5e-5,
            output_dir=output_directory
        )
        print("-" * 60)
        print(f"[SUCCESS] Proses pembelajaran AI selesai sempurna!")
        print(f"[SUCCESS] Otak pintar NLLB berhasil disimpan di folder: {output_directory}")
    except Exception as e:
        print(f"\n[ERROR] Terjadi kegagalan saat training: {e}")
        print("[SOLUSI] Pastikan semua library di Langkah 1 sudah terinstal sempurna.")

if __name__ == "__main__":
    main()