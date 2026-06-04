"""
train_nllb.py
-------------
Skrip untuk mengeksekusi proses fine-tuning model neural NLLB-200
secara BIDIREKSIONAL: Hokkien ↔ Indonesian.

Satu model tunggal dilatih untuk kedua arah secara bergantian setiap epoch
(weight sharing), sehingga menghemat memori tanpa mengorbankan kemampuan
translasi di kedua arah.

Checkpoint akhir dapat langsung dimuat oleh translate.py dengan
--model nllb untuk kedua arah (--direction hok_to_id maupun id_to_hok).
"""

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dataset import DatasetLoader
from models import BidirectionalNLLBTrainer


def main():
    print("=" * 60)
    print("[INFO] MEMULAI PIPELINE TRAINING BIDIREKSIONAL")
    print("[INFO] Hokkien (min_Latn) ↔ Indonesian (ind_Latn)")
    print("=" * 60)

    # 1. Muat dataset kalimat paralel
    loader = DatasetLoader()
    dataset = loader.load()
    forward_dataset = dataset.sentences_only()   # Hokkien → Indonesian

    print(f"[INFO] Data maju (Hokkien→ID) : {len(forward_dataset)} kalimat.")

    # Dataset terbalik (Indonesian → Hokkien) dibangun otomatis dari pasangan
    # yang sama; jika DatasetLoader-mu punya load_reverse(), aktifkan baris
    # di bawah ini untuk menggunakan data terbalik yang lebih akurat:
    #
    #   reverse_dataset = loader.load_reverse().sentences_only()
    #
    # Untuk saat ini kita andalkan pembalikan otomatis di BidirectionalNLLBTrainer.
    reverse_dataset = None

    # 2. Inisialisasi trainer bidireksional
    print("[INFO] Mengunduh pre-trained checkpoint dari HuggingFace "
          "(facebook/nllb-200-distilled-600M)...")

    trainer = BidirectionalNLLBTrainer(
        hokkien_lang="min_Latn",
        indonesian_lang="ind_Latn",
        device="cuda",          # ganti ke "cpu" jika tidak ada GPU
        max_new_tokens=128,
    )

    # 3. Jalankan training bidireksional
    output_directory = "./checkpoints/nllb_taiwanese"
    print(f"[INFO] Memulai training bidireksional sebanyak 3 epoch...")
    print(f"[INFO] Setiap epoch melatih dua arah secara bergantian.")
    print(f"[INFO] Batch size kecil (4) untuk menghemat RAM.")
    print("-" * 60)

    try:
        trainer.train(
            forward_dataset=forward_dataset,
            reverse_dataset=reverse_dataset,   # None = dibalik otomatis
            epochs=3,
            batch_size=4,
            lr=5e-5,
            output_dir=output_directory,
        )

        print("-" * 60)
        print(f"[SUCCESS] Proses pembelajaran AI selesai sempurna!")
        print(f"[SUCCESS] Checkpoint tersimpan di: {output_directory}")
        print()
        print("[CARA PAKAI]")
        print(f"  Hokkien → ID : python translate.py --model nllb --direction hok_to_id")
        print(f"  ID → Hokkien : python translate.py --model nllb --direction id_to_hok")

    except Exception as e:
        print(f"\n[ERROR] Terjadi kegagalan saat training: {e}")
        print("\n[TRACEBACK LENGKAP]")
        traceback.print_exc()
        print("\n[SOLUSI] Lihat traceback di atas untuk menemukan akar masalahnya.")


if __name__ == "__main__":
    main()
