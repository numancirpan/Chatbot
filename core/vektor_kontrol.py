"""Calisan makinede sorgu vektorlerinin dogrulugunu olcer (canli sunucuda tek komutla).

int8 sorgu modeli islemciye gore farkli sonuc verebiliyor: onnxruntime, VNNI'siz AVX2/AVX512
islemcide int8 carpimi icin tasabilen bir komut kullaniyor (belgesi: "saturation"). Ayni kodla
GitHub'in bir makine turunde K1 %86,2, otekinde %81,9 cikti (27 Ara); canli sunucu (AMD EPYC 7551)
VNNI'siz turde.

Imaj hazirlanirken (pipeline/build_vectors.py) asagidaki sorularin tam hassasiyetli (fp32) model
ile hesaplanmis vektorleri db/vectors/sorgu_kontrol.npy dosyasina yazilir. Bu komut ayni sorulari
bu makinedeki sorgu modeliyle hesaplar ve karsilastirir:
  - kosinus benzerligi (1'e ne kadar yakinsa o kadar ayni),
  - belge aramasinda ilk 5 sonucun fp32 sorgu vektoruyle ayni gelip gelmedigi.

Kullanim (sunucuda, ~/chatbot icinde):
  docker compose -f docker-compose.prod.yml exec api python -m core.vektor_kontrol
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

from core.light_search import ONNX_DIR, QUERY_PREFIX, VECTOR_DIR, NumpyVectorStore, OnnxE5Encoder

REFERENCE_FILE = "sorgu_kontrol.npy"
TOP_K = 5

# Ogrencilerin sordugu turden genel sorular (test kumelerinden alinmadi).
QUERIES = [
    "Staj başvurusu nasıl yapılır?",
    "Bütünleme sınavına kimler girebilir?",
    "Kayıt dondurma için ne gerekir?",
    "Çift anadal için not ortalaması kaç olmalı?",
    "Yaz okulunda en fazla kaç AKTS ders alınabilir?",
    "Ders ekleme bırakma ne zaman?",
    "Devamsızlık sınırı yüzde kaç?",
    "Mezun olmak için kaç kredi gerekir?",
    "Harç ücreti ne kadar?",
    "Yatay geçiş başvurusu ne zaman yapılır?",
    "Öğrenci belgesi nereden alınır?",
    "Mazeret sınavına nasıl başvurulur?",
    "Disiplin cezası alan öğrenci burs alabilir mi?",
    "Ders muafiyeti için hangi belgeler gerekir?",
    "Final sınavı ne zaman başlıyor?",
    "Transkript nasıl alınır?",
    "Kurum içi yatay geçiş şartları nelerdir?",
    "Staj defteri ne zaman teslim edilir?",
    "Not ortalaması nasıl hesaplanır?",
    "Erasmus başvurusu için dil şartı var mı?",
]


def write_reference(encoder: OnnxE5Encoder, vector_dir: str = VECTOR_DIR) -> str:
    """Sorularin vektorlerini verilen (fp32) modelle hesaplayip kaydeder."""
    path = os.path.join(vector_dir, REFERENCE_FILE)
    os.makedirs(vector_dir, exist_ok=True)
    np.save(path, encoder.encode(QUERIES, prefix=QUERY_PREFIX).astype(np.float32))
    return path


def _cpu_summary() -> str:
    try:
        text = open("/proc/cpuinfo", encoding="utf-8").read()
    except OSError:
        return "islemci bilgisi okunamadi"
    name = next((line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith("model name")), "?")
    flags = set(next((line.split(":", 1)[1].split() for line in text.splitlines() if line.startswith("flags")), []))
    vnni = "var" if flags & {"avx512_vnni", "avx_vnni"} else "yok"
    return f"{name} (VNNI {vnni})"


def check(model_dir: str = ONNX_DIR, vector_dir: str = VECTOR_DIR, encoder: Optional[OnnxE5Encoder] = None) -> dict:
    reference = np.load(os.path.join(vector_dir, REFERENCE_FILE))
    if len(reference) != len(QUERIES):
        raise ValueError("kontrol dosyasi bu sorularla uretilmemis; imaj yeniden olusturulmali")
    store = NumpyVectorStore(encoder=encoder, vector_dir=vector_dir, model_dir=model_dir)
    live = store.encoder.encode(QUERIES, prefix=QUERY_PREFIX)
    cosines = (live * reference).sum(axis=1)
    same_top = 0
    for live_vector, reference_vector in zip(live, reference):
        live_ids = [doc.metadata["chunk_id"] for doc in store.search_vector(live_vector, TOP_K)]
        reference_ids = [doc.metadata["chunk_id"] for doc in store.search_vector(reference_vector, TOP_K)]
        same_top += set(live_ids) == set(reference_ids)
    return {"min": float(cosines.min()), "mean": float(cosines.mean()), "same_top": same_top, "n": len(QUERIES)}


def main() -> None:
    result = check()
    print(f"islemci: {_cpu_summary()}")
    print(f"kosinus (fp32'ye gore): en dusuk {result['min']:.4f}, ortalama {result['mean']:.4f}")
    print(f"ilk {TOP_K} sonucu fp32 ile ayni gelen soru: {result['same_top']}/{result['n']}")


if __name__ == "__main__":
    main()
