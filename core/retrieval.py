"""Arama bilesenleri: e5 embedding fonksiyonu, BM25 arama ve ChromaDB/model sabitleri."""

import math
import os
import re
from collections import Counter
from typing import Dict, List, Optional, Set

from rank_bm25 import BM25Okapi

from core.etiketler import document_labels
from core.text import tokenize


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_DIR = os.path.join(ROOT_DIR, "db", "chroma_db")


COLLECTION_NAME = "langchain"


EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"


RERANKER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


RERANK_POOL = 20


def build_embedding_function():
    """DB kurulumu ve sorgu ayni ayari kullanmali; e5 'query:'/'passage:' onekleriyle egitildi."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"local_files_only": True},
        encode_kwargs={"prompt": "passage: ", "normalize_embeddings": True},
        query_encode_kwargs={"prompt": "query: ", "normalize_embeddings": True},
    )


def index_text(chunk: Dict) -> str:
    """Aramada kullanilan metin: belge basligi + parcanin metni.

    Bir parca cogu zaman konusunun adini tasimaz ("b) Iki programda da ortak sayilan dersler...");
    konuyu soyleyen sayfanin basligidir ("Cift Anadal ve Yandal"). Baslik onceden site menusuyle
    kaza eseri metne giriyordu; menu temizlenince bilerek ekleniyor. BM25, e5 vektorleri ve
    reranker ayni metni gorur. Cevap isteminde ve kaynak listesinde parcanin kendisi kullanilir.
    """
    content = chunk.get("content", "")
    title = " ".join(str(chunk.get("source_title", "")).split())
    # Her belge Duzce Universitesi'ne ait; bu on ek ayirt edici degil, yalniz metni uzatir.
    title = re.sub(r"^(?:T\.\s*C\.\s*)?D[uü]zce [UÜ]niversitesi(?:'n[ie]n)?\s+", "", title, flags=re.IGNORECASE)
    # smart_chunker'in "baglam"i (madde no, madde/fikra basligi) aramaya eklenmez: ekli halde K1 soru
    # duzeyinde 3-4 puan dustu (PR #59, 24 Ara), baska belgelerin maddeleri one cikti. Baglam yalniz
    # cevap isteminde "Bolum:" satiri olarak kullanilir (core/chatbot.py _format_evidence_text).
    if not title or title.lower() in content[:200].lower():
        return content
    return f"{title}\n{content}"


# Turkce sondan eklemeli: "takvim", "takvimi", "takvimde" ayri kelime sayilirsa "akademik takvim"
# sorusu "Akademik Takvimi" basligini bulamaz. BM25 her kelimenin ilk BM25_PREFIX harfini kullanir (4: CI olcumunde 5 harften iyi cikti, PR #49)
# (Turkce bilgi erisiminde bilinen basit kok yaklasimi). Sayilar ve kisa kelimeler oldugu gibi kalir.
BM25_PREFIX = int(os.getenv("CHATBOT_BM25_PREFIX", "4"))


def search_tokens(text: str, prefix: int = None) -> List[str]:
    prefix = BM25_PREFIX if prefix is None else prefix
    tokens = tokenize(text)
    if prefix <= 0:
        return tokens
    return [token if token.isdigit() else token[:prefix] for token in tokens]


# Yalniz BM25 sorgusundan cikarilan soru kelimeleri. Yonetmelikler soru sormaz: "nelerdir" butun veride
# birkac parcada gectigi icin BM25'te konu kelimesinden agir basiyordu ("Disiplin cezasi turleri
# nelerdir?" sorusunda "nelerdir" 6,3, "disiplin" 1,7 agirlik aliyordu). Liste genel Turkce/Ingilizce
# soru kelimeleri ve soru ekleridir; test sorularina bakilarak secilmedi. e5 soruyu aynen alir.
# Karsilastirma normalize_text sonrasi tam kelimeyle yapilir ("kim" cikar, "kimlik" kalir).
QUERY_STOPWORDS = frozenset(
    {
        # Turkce soru kelimeleri
        "ne", "neler", "nedir", "nelerdir", "nedirler", "nasil", "nasildir", "kac", "kacinci", "hangi",
        "hangisi", "hangileri", "nerede", "nereden", "nereye", "neresi", "niye", "nicin", "kim", "kimdir",
        "kimler", "acaba", "lutfen",
        # soru ekleri (normalize_text sonrasi mi/mu iki bicime iner)
        "mi", "mu", "midir", "mudur", "miyim", "muyum", "misin", "musun", "miyiz", "muyuz",
        "miydi", "muydu", "mudir",
        # Ingilizce soru kelimeleri. normalize_text Turkce harfleri sadelestirdigi icin Turkce bir kelimeyle
        # cakisanlar listede yok: "is" = "iş", "can", "a", "i" gibi.
        "what", "which", "when", "where", "who", "whom", "why", "how", "does", "should", "would", "could",
        "the", "of",
    }
)


def query_search_tokens(text: str) -> List[str]:
    """BM25 sorgusunun kelimeleri: soru kelimeleri atilir; hepsi soru kelimesiyse asil soru kullanilir."""
    words = tokenize(text)
    kept = [word for word in words if word not in QUERY_STOPWORDS] or words
    if BM25_PREFIX <= 0:
        return kept
    return [word if word.isdigit() else word[:BM25_PREFIX] for word in kept]


def use_shared_statistics(bm25: BM25Okapi, shared: List[int]) -> None:
    """Kelime agirligi (IDF) ve ortalama uzunluk, bolum secmeyen ogrencinin de gordugu ortak belgelerden hesaplanir.

    Bir bolumun belgeleri baskasinin aramasina girmiyor ama kelimeleri sayiliyordu: uc fakulte eklenince "staj",
    "ders" gibi kelimelerin agirligi dusuyor, Bilgisayar ogrencisinin gordugu sira degisiyordu (30 Ara, K1 yalniz
    BM25: 86,2 -> 84,0; bu hesapla 87,2). Yeni bolum eklemek artik obur bolumlerin aramasini degistirmez.
    Ortak belgelerde hic gecmeyen kelime (bolume ozgu ad, ders kodu) butun belgelerdeki agirligini korur.
    """
    counts = Counter(word for i in shared for word in bm25.doc_freqs[i])
    size = len(shared)
    idf = {word: math.log(size - n + 0.5) - math.log(n + 0.5) for word, n in counts.items()}
    floor = bm25.epsilon * sum(idf.values()) / len(idf)  # rank_bm25: belgelerin yarisindan cogunda gecen kelime
    bm25.idf.update({word: value if value >= 0 else floor for word, value in idf.items()})
    bm25.avgdl = sum(bm25.doc_len[i] for i in shared) / size


class BM25Search:
    def __init__(self, chunks: List[Dict]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([search_tokens(index_text(chunk)) for chunk in chunks])
        labels = document_labels()
        shared = [i for i, chunk in enumerate(chunks) if not (chunk.get("etiket") and labels.only_when_chosen(chunk["etiket"]))]
        if 0 < len(shared) < len(chunks):
            use_shared_statistics(self.bm25, shared)

    def search(self, query: str, k: int = 5, allowed_indexes: Optional[Set[int]] = None) -> List[Dict]:
        query_tokens = query_search_tokens(query)
        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)
        if allowed_indexes:
            ranked_indexes = sorted(allowed_indexes, key=lambda i: scores[i], reverse=True)
        else:
            ranked_indexes = scores.argsort()[::-1].tolist()

        results = []
        for index in ranked_indexes:
            if len(results) >= k:
                break
            if scores[index] <= 0 and results:
                break
            results.append(self.chunks[index])
        return results
