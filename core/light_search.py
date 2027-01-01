"""Torch'suz vektor arama: sorgu gommesi ONNX (int8) ile, belge vektorleri numpy dosyasindan.

Neden: 1 GB RAM'li Oracle sunucusunda api konteyneri torch + sentence-transformers + ChromaDB
ile ~780 MB tutuyordu. Ayni e5 modeli ONNX'e cevrilip int8'e sikistirilinca ve belge vektorleri
imaj olusturulurken bir kez hesaplanip numpy dosyasina yazilinca torch ve ChromaDB'ye gerek
kalmiyor. Arama ayni: e5 "query:"/"passage:" onekleri, ortalama havuzlama, normalize, kosinus.

Dosyalar (imaj olusturulurken `python pipeline/build_vectors.py` uretir, repoda tutulmaz):
  models/e5-onnx/model_int8.onnx, models/e5-onnx/tokenizer.json
  db/vectors/vectors.npy (float32, satir basina bir parca), db/vectors/ids.json (chunk_id listesi)
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX_DIR = os.path.join(ROOT_DIR, "models", "e5-onnx")
VECTOR_DIR = os.path.join(ROOT_DIR, "db", "vectors")
VECTORS_FILE = "vectors.npy"
IDS_FILE = "ids.json"
# Kelime gomme tablosu (250 bin satir x 384) modelden ayrilip float16 numpy dosyasi olarak
# diskte tutulur ve bellege eslenir (mmap): yalniz sorgudaki kelimelerin satirlari okunur.
WORD_TABLE_FILE = "word_embeddings.npy"
# Once ORT bicimi (bellekte dosya kadar yer tutar), sonra sikistirilmis ONNX, en son tam model.
MODEL_FILES = ("model_int8.ort", "model_int8.onnx", "model.onnx")
MAX_LENGTH = 512  # sentence-transformers'in e5-small icin kullandigi uzunluk
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "
QUERY_CACHE = 64  # saklanan sorgu vektoru sayisi (her biri 1,5 KB)


def light_files_exist(model_dir: str = ONNX_DIR, vector_dir: str = VECTOR_DIR) -> bool:
    has_model = any(os.path.exists(os.path.join(model_dir, name)) for name in MODEL_FILES)
    return (
        has_model
        and os.path.exists(os.path.join(model_dir, "tokenizer.json"))
        and os.path.exists(os.path.join(vector_dir, VECTORS_FILE))
        and os.path.exists(os.path.join(vector_dir, IDS_FILE))
    )


def read_vector_count(vector_dir: str = VECTOR_DIR) -> int:
    try:
        with open(os.path.join(vector_dir, IDS_FILE), "r", encoding="utf-8") as f:
            return len(json.load(f))
    except Exception:
        return 0


class OnnxE5Encoder:
    """e5 modelini ONNX Runtime ile calistirir; sentence-transformers'in yaptigini taklit eder."""

    def __init__(
        self,
        model_dir: str = ONNX_DIR,
        max_length: int = MAX_LENGTH,
        threads: Optional[int] = None,
        optimization: Optional[str] = None,
        model_format: Optional[str] = None,
        prepacking: Optional[bool] = None,
    ):
        import onnxruntime as ort

        from core import settings

        threads = settings.ONNX_THREADS if threads is None else threads
        optimization = (settings.ONNX_OPTIMIZATION if optimization is None else optimization).lower()
        model_format = (settings.ONNX_FORMAT if model_format is None else model_format).lower()
        prepacking = settings.ONNX_PREPACKING if prepacking is None else prepacking
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_length)
        pad_token = "<pad>" if self.tokenizer.token_to_id("<pad>") is not None else "[PAD]"
        pad_id = self.tokenizer.token_to_id(pad_token) or 0
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)

        candidates = [name for name in MODEL_FILES if os.path.exists(os.path.join(model_dir, name))]
        if model_format == "onnx":
            candidates = [name for name in candidates if name.endswith(".onnx")] or candidates
        model_path = os.path.join(model_dir, candidates[0])
        options = ort.SessionOptions()
        if not prepacking:
            # Onceden paketleme agirliklarin hizli bir kopyasini cikarir; kapatmak bellegi azaltir.
            options.add_session_config_entry("session.disable_prepacking", "1")
        if threads:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
        levels = {
            "none": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
            "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        }
        options.graph_optimization_level = levels.get(optimization, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
        # Bellek: ara tamponlari tekrar kullanan arena kapali kalirsa uzun bir istekten sonra
        # bellek geri verilir. 1 GB sunucuda tepe degerden cok kalici kullanim onemli.
        options.enable_cpu_mem_arena = False
        # Not: ORT bicimini Python'dan bayt olarak verip "agirliklari baytlardan oku" ayarini
        # kullanmak guvenli degil (baglama bayti kopyalayip birakiyor, sonuc bozuluyor); dosya
        # yolu ile yuklenir.
        self.session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
        self.input_names = {item.name for item in self.session.get_inputs()}
        # Kelime tablosu modelden ayrildiysa model kelime kimlikleri yerine gomme vektorlerini ister.
        self.embeds_input = next(
            (item.name for item in self.session.get_inputs() if item.type == "tensor(float)"), None
        )
        self.word_table = None
        table_path = os.path.join(model_dir, WORD_TABLE_FILE)
        if self.embeds_input and os.path.exists(table_path):
            self.word_table = np.load(table_path, mmap_mode="r")
        self.model_path = model_path

    def encode(self, texts: Sequence[str], prefix: str = "", batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        parts = []
        for start in range(0, len(texts), batch_size):
            batch = [f"{prefix}{text}" for text in texts[start : start + batch_size]]
            encodings = self.tokenizer.encode_batch(batch)
            input_ids = np.array([item.ids for item in encodings], dtype=np.int64)
            attention_mask = np.array([item.attention_mask for item in encodings], dtype=np.int64)
            feeds = {"attention_mask": attention_mask}
            if "input_ids" in self.input_names:
                feeds["input_ids"] = input_ids
            if self.word_table is not None:
                feeds[self.embeds_input] = np.asarray(self.word_table[input_ids], dtype=np.float32)
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.zeros_like(input_ids)
            hidden = self.session.run(None, feeds)[0]  # (batch, tokens, boyut)
            mask = attention_mask[..., None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            parts.append((pooled / np.clip(norms, 1e-12, None)).astype(np.float32))
        return np.vstack(parts)

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode([query], prefix=QUERY_PREFIX)[0]


class _Doc:
    """hybrid_search LangChain Document bekledigi icin yalniz metadata tasiyan kucuk nesne."""

    __slots__ = ("metadata", "score")

    def __init__(self, chunk_id: str, score: float):
        self.metadata: Dict[str, str] = {"chunk_id": chunk_id}
        self.score = score


class NumpyVectorStore:
    """ChromaDB'nin `similarity_search(query, k)` arayuzunu numpy ile saglar."""

    def __init__(
        self,
        encoder: Optional[OnnxE5Encoder] = None,
        vector_dir: str = VECTOR_DIR,
        model_dir: str = ONNX_DIR,
    ):
        with open(os.path.join(vector_dir, IDS_FILE), "r", encoding="utf-8") as f:
            self.ids: List[str] = json.load(f)
        self.vectors = np.load(os.path.join(vector_dir, VECTORS_FILE)).astype(np.float32, copy=False)
        if len(self.ids) != len(self.vectors):
            raise ValueError(f"vektor sayisi ({len(self.vectors)}) ile kimlik sayisi ({len(self.ids)}) farkli")
        self.encoder = encoder or OnnxE5Encoder(model_dir)
        self._query_vectors: "OrderedDict[str, np.ndarray]" = OrderedDict()

    def query_vector(self, query: str) -> np.ndarray:
        """Sorunun vektoru. Ayni arama metni bir soruda birkac kez geciyor (duyuru aramasi, bolumun kendi belgeleri) ve
        gunluk dil sozleri (core/gunluk_dil.py) sorudan soruya ayni; son QUERY_CACHE metin yeniden hesaplanmaz."""
        vector = self._query_vectors.get(query)
        if vector is None:
            vector = self.encoder.encode_query(query).astype(np.float32)
            self._query_vectors[query] = vector
            if len(self._query_vectors) > QUERY_CACHE:
                self._query_vectors.popitem(last=False)
        else:
            self._query_vectors.move_to_end(query)
        return vector

    def __len__(self) -> int:
        return len(self.ids)

    def search_vector(self, query_vector: np.ndarray, k: int) -> List[_Doc]:
        if not len(self.ids):
            return []
        scores = self.vectors @ query_vector.astype(np.float32)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [_Doc(self.ids[i], float(scores[i])) for i in top]

    def similarity_search(self, query: str, k: int = 4) -> List[_Doc]:
        return self.search_vector(self.query_vector(query), k)
