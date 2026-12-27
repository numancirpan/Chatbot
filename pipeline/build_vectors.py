"""
build_vectors.py

Hafif arama icin dosyalari hazirlar (core/light_search.py):
  1. e5 modelinin ONNX halini ve tokenizer'ini Hugging Face'ten indirir -> models/e5-onnx/
  2. Modeli int8'e sikistirir (agirliklar ~470 MB -> ~120 MB) ve yalniz sikistirilmisi tutar
  3. data/chunks.json'daki her parcanin vektorunu bu modelle hesaplar -> db/vectors/

Imaj olusturulurken (Dockerfile) ve GitHub Actions'ta calisir; internet ister.
Belge ve sorgu vektorleri ayni modelle hesaplandigi icin birbiriyle uyumludur.

  python pipeline/build_vectors.py            # indir + sikistir + vektorleri yaz
  python pipeline/build_vectors.py --check    # ayrica sentence-transformers ile benzerligi olc
  python pipeline/build_vectors.py --no-quantize
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.chatbot import enrich_chunk_metadata  # noqa: E402
from core.vektor_kontrol import write_reference  # noqa: E402
from core.light_search import (  # noqa: E402
    IDS_FILE,
    ONNX_DIR,
    PASSAGE_PREFIX,
    QUERY_PREFIX,
    VECTOR_DIR,
    VECTORS_FILE,
    WORD_TABLE_FILE,
    OnnxE5Encoder,
)
from core.retrieval import EMBEDDING_MODEL_NAME, index_text  # noqa: E402

CHUNKS_FILE = os.path.join(ROOT_DIR, "data", "chunks.json")
# Modelin ONNX dosyasi once resmi depoda aranir; yoksa ayni modelin ONNX'e cevrilmis kopyasi.
ONNX_SOURCES = [
    (EMBEDDING_MODEL_NAME, "onnx/model.onnx"),
    ("Xenova/multilingual-e5-small", "onnx/model.onnx"),
]
TOKENIZER_SOURCES = [
    (EMBEDDING_MODEL_NAME, "tokenizer.json"),
    ("Xenova/multilingual-e5-small", "tokenizer.json"),
]


# int8 sikistirma bicimi (onnxruntime quantize_dynamic):
#   s8      agirlik isaretli 8 bit (27 Ara'ya kadar varsayilan)
#   s8-7bit agirlik 7 bit (reduce_range): VNNI'siz AVX2/AVX512 islemcide u8*s8 carpimi tasmasin
#   u8      agirlik isaretsiz 8 bit (u8*u8): tasma sorunu yok, ama ~%40 yavas
# onnxruntime belgesi VNNI'siz islemcide per-channel ile reduce_range'i oneriyor. s8, VNNI'li ve VNNI'siz
# makinede farkli sorgu vektoru verdi: ayni kodla K1 (Bilgisayar Muh. secili) %86,2 ve %81,9. Canli sunucu
# (AMD EPYC 7551) VNNI'siz. s8-7bit iki turde de birebir ayni sonucu verdi (%83,0), bellek ve hiz ayni
# (deney PR'i #107, 6 makine).
INT8_MODES = ("s8", "s8-7bit", "u8")
INT8_MODE = "s8-7bit"


def download_first(sources):
    from huggingface_hub import hf_hub_download

    errors = []
    for repo_id, filename in sources:
        try:
            path = hf_hub_download(repo_id=repo_id, filename=filename)
            print(f"indirildi: {repo_id}/{filename}")
            return path
        except Exception as exc:  # dosya o depoda yoksa siradakine gec
            errors.append(f"{repo_id}/{filename}: {exc}")
    raise RuntimeError("Model dosyasi indirilemedi:\n" + "\n".join(errors))


def prepare_model(model_dir: str, quantize: bool, fp32_dir: str = "", int8_mode: str = INT8_MODE) -> None:
    os.makedirs(model_dir, exist_ok=True)
    tokenizer = download_first(TOKENIZER_SOURCES)
    shutil.copyfile(tokenizer, os.path.join(model_dir, "tokenizer.json"))
    source = download_first(ONNX_SOURCES)
    if fp32_dir:
        # Belge vektorleri icin tam hassasiyetli model (imaja girmez, yalniz hazirlikta kullanilir)
        os.makedirs(fp32_dir, exist_ok=True)
        shutil.copyfile(tokenizer, os.path.join(fp32_dir, "tokenizer.json"))
        shutil.copyfile(source, os.path.join(fp32_dir, "model.onnx"))
    if not quantize:
        shutil.copyfile(source, os.path.join(model_dir, "model.onnx"))
        return
    from onnxruntime.quantization import QuantType, quantize_dynamic

    target = os.path.join(model_dir, "model_int8.onnx")
    cut = os.path.join(model_dir, "model_cut.onnx")
    if split_word_embeddings(source, cut, os.path.join(model_dir, WORD_TABLE_FILE)):
        source_size = os.path.getsize(source)
        source = cut
    else:
        source_size = os.path.getsize(source)
    # Dinamik int8: agirliklar 8 bit saklanir, aktivasyonlar calisma aninda olceklenir.
    # per_channel: her cikis kanali kendi olcegini alir; tek olcege gore daha az hassasiyet kaybi.
    if int8_mode == "u8":
        quantize_dynamic(source, target, weight_type=QuantType.QUInt8, per_channel=True)
    else:
        quantize_dynamic(source, target, weight_type=QuantType.QInt8, per_channel=True, reduce_range=int8_mode == "s8-7bit")
    for stale in (os.path.join(model_dir, "model.onnx"), cut):
        if os.path.exists(stale):
            os.remove(stale)
    print(f"sikistirildi: {source_size / 1e6:.0f} MB -> {os.path.getsize(target) / 1e6:.0f} MB")
    if convert_to_ort_format(target):
        os.remove(target)  # ORT bicimi varken .onnx imaji buyutmekten baska ise yaramaz


def split_word_embeddings(onnx_path: str, out_path: str, table_path: str) -> bool:
    """Kelime gomme tablosunu modelden ayirir.

    Tablo 250 bin kelime x 384 boyut; modelin agirliklarinin ~%80'i. ONNX Runtime onu bellege
    tam aciyor (int8 dosya 118 MB iken api ~410 MB tutuyordu). Tablo float16 numpy dosyasina
    yazilir, modelden cikarilir ve kelime aramasi (Gather) Python'da bellege eslenmis dosyadan
    yapilir. Modelin geri kalani (transformer katmanlari) int8'e sikistirilir.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(onnx_path)
    graph = model.graph
    initializers = {item.name: item for item in graph.initializer}
    target = None
    for node in graph.node:
        if node.op_type == "Gather" and node.input and node.input[0] in initializers:
            dims = list(initializers[node.input[0]].dims)
            if len(dims) == 2 and dims[0] >= 10000:
                target = node
                break
    if target is None:
        print("kelime tablosu bulunamadi, model oldugu gibi sikistirilacak")
        return False
    table = numpy_helper.to_array(initializers[target.input[0]])
    np.save(table_path, table.astype(np.float16))
    graph.node.remove(target)
    graph.initializer.remove(initializers[target.input[0]])
    graph.input.append(helper.make_tensor_value_info(target.output[0], TensorProto.FLOAT, ["batch", "tokens", table.shape[1]]))
    used = {name for node in graph.node for name in node.input}
    for item in list(graph.input):
        if item.name == "input_ids" and item.name not in used:
            graph.input.remove(item)  # konum kimlikleri hesaplanmiyorsa input_ids artik gereksiz
    onnx.save(model, out_path)
    print(f"kelime tablosu ayrildi: {table.shape[0]} x {table.shape[1]} -> {os.path.getsize(table_path) / 1e6:.0f} MB (float16, mmap)")
    return True


def convert_to_ort_format(onnx_path: str) -> bool:
    """ONNX Runtime'in kendi bicimine (.ort) cevirir: calisirken agirliklar dosya baytlarindan
    dogrudan okunur ve bellekte ikinci kopya olusmaz. Olmazsa .onnx ile devam edilir."""
    import subprocess

    command = [sys.executable, "-m", "onnxruntime.tools.convert_onnx_models_to_ort", onnx_path,
               "--optimization_style", "Fixed"]
    result = subprocess.run(command, capture_output=True, text=True)
    ort_path = os.path.splitext(onnx_path)[0] + ".ort"
    if result.returncode != 0 or not os.path.exists(ort_path):
        print("ORT bicimine cevrilemedi, .onnx kullanilacak:\n" + result.stdout[-1500:] + result.stderr[-1500:])
        return False
    # Cevirici yanina yardimci dosyalar da yazar; yalniz .ort gerekli
    for name in os.listdir(os.path.dirname(onnx_path)):
        if name.endswith((".config", ".with_runtime_opt.ort")):
            os.remove(os.path.join(os.path.dirname(onnx_path), name))
    print(f"ORT bicimi: {os.path.getsize(ort_path) / 1e6:.0f} MB")
    return True


def load_chunks():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    if isinstance(chunks, dict):
        chunks = [chunks]
    return [enrich_chunk_metadata(chunk) for chunk in chunks]


def build_vectors(model_dir: str, vector_dir: str) -> OnnxE5Encoder:
    """Belge vektorlerini model_dir'deki modelle hesaplar."""
    chunks = load_chunks()
    encoder = OnnxE5Encoder(model_dir)
    started = time.time()
    vectors = encoder.encode([index_text(chunk) for chunk in chunks], prefix=PASSAGE_PREFIX)
    os.makedirs(vector_dir, exist_ok=True)
    np.save(os.path.join(vector_dir, VECTORS_FILE), vectors.astype(np.float32))
    with open(os.path.join(vector_dir, IDS_FILE), "w", encoding="utf-8") as f:
        json.dump([chunk["chunk_id"] for chunk in chunks], f)
    print(f"{len(chunks)} parca vektoru yazildi ({vectors.shape[1]} boyut, {time.time() - started:.0f} sn) -> {vector_dir}")
    return encoder


def check_against_sentence_transformers(encoder: OnnxE5Encoder, sample: int = 24) -> float:
    """ONNX vektorlerinin eski yolla (sentence-transformers) ne kadar ayni oldugunu olcer."""
    from sentence_transformers import SentenceTransformer

    chunks = load_chunks()[:sample]
    texts = [index_text(chunk) for chunk in chunks]
    queries = ["Yaz okulunda en fazla kaç AKTS ders alınabilir?", "Staj başvurusu nasıl yapılır?", "bütünleme sınavı"]
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    reference = model.encode([PASSAGE_PREFIX + t for t in texts] + [QUERY_PREFIX + q for q in queries], normalize_embeddings=True)
    mine = np.vstack([encoder.encode(texts, prefix=PASSAGE_PREFIX), encoder.encode(queries, prefix=QUERY_PREFIX)])
    cosines = (reference * mine).sum(axis=1)
    print(f"sentence-transformers ile kosinus benzerligi: en dusuk {cosines.min():.4f}, ortalama {cosines.mean():.4f}")
    return float(cosines.min())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=ONNX_DIR)
    parser.add_argument("--vector-dir", default=VECTOR_DIR)
    parser.add_argument("--no-quantize", action="store_true", help="int8'e sikistirma (daha cok bellek)")
    parser.add_argument("--int8-mode", choices=INT8_MODES, default=INT8_MODE, help="int8 agirlik bicimi")
    parser.add_argument("--skip-download", action="store_true", help="models/e5-onnx hazirsa yalniz vektorleri yaz")
    parser.add_argument("--check", action="store_true", help="sentence-transformers ile karsilastir")
    parser.add_argument(
        "--passage-model",
        choices=["int8", "fp32"],
        default="fp32",
        help="belge vektorlerini hangi modelle hesapla (sorgu her zaman --model-dir'deki modelle)",
    )
    args = parser.parse_args()

    fp32_dir = os.path.join(os.path.dirname(args.model_dir), "e5-onnx-fp32") if args.passage_model == "fp32" else ""
    if not args.skip_download:
        prepare_model(args.model_dir, quantize=not args.no_quantize, fp32_dir=fp32_dir, int8_mode=args.int8_mode)
    encoder = build_vectors(fp32_dir or args.model_dir, args.vector_dir)
    if fp32_dir or args.no_quantize:
        # Canli sunucudaki sorgu vektoru kontrolu icin fp32 karsiliklar (core/vektor_kontrol.py)
        print("kontrol vektorleri yazildi:", write_reference(encoder, args.vector_dir))
    if args.check:
        check_against_sentence_transformers(encoder)
        if fp32_dir:
            print("sorgu modeli (int8):")
            check_against_sentence_transformers(OnnxE5Encoder(args.model_dir))


if __name__ == "__main__":
    main()
