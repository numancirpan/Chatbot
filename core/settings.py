"""Projenin tek ayar noktasi.

Her deger su siraya gore okunur:
  1. Ortam degiskeni (or. PowerShell'de `$env:CHATBOT_MODEL="qwen3:14b"`)
  2. Proje kokundeki `.env` dosyasi (ornek: `.env.example`)
  3. Asagidaki varsayilan

Boylece makineye gore ayar degistirmek icin kod degismez; `.env` Git'e girmez.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT_DIR / ".env"

_TRUE = {"1", "true", "yes", "evet", "on"}
_FALSE = {"0", "false", "no", "hayir", "off"}


def load_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE satirlarini okur. Bos satir ve # ile baslayan yorumlar atlanir.

    Ortamda zaten tanimli olan degiskenlere dokunmaz: ortam degiskeni .env'den
    once gelir. Kucuk tutmak icin python-dotenv yerine bu yeterli.
    """
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def _text(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _flag(name: str, default: bool) -> bool:
    value = os.getenv(name, "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return default


def _number(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    try:
        return int(value) if value else default
    except ValueError:
        return default


def _items(name: str, default: str) -> list[str]:
    return [item.strip() for item in _text(name, default).split(",") if item.strip()]


load_env_file(ENV_FILE)

# --- LLM ---
# ollama (varsayilan, yerel) | openai (OpenAI uyumlu servis) | stub (sahte, testler icin)
LLM_PROVIDER = _text("LLM_PROVIDER", "ollama").lower()
# Yalnizca LLM_PROVIDER=stub icin: sahte model cevabi bu kadar saniye bekletir (CI'daki yuk olcumu)
STUB_SECONDS = _number("CHATBOT_STUB_SECONDS", 0)
# Yalnizca LLM_PROVIDER=openai icin: servisin adresi (or. https://.../v1) ve anahtari
LLM_API_BASE_URL = _text("LLM_API_BASE_URL", "")
LLM_API_KEY = _text("LLM_API_KEY", "")

# --- Ollama ---
OLLAMA_BASE_URL = _text("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
# Bos birakilirsa core/chatbot.py PREFERRED_MODELS icinden kurulu ilk modeli secer.
ANSWER_MODEL = _text("CHATBOT_MODEL", "")
JUDGE_MODEL = _text("CHATBOT_JUDGE_MODEL", "qwen3.6:35b-a3b")
# Cevap yazan modele giden kanit parcasi sayisi (tek ayar). Parcalar ortalama ~700, en fazla 1200
# karakter; 20 parca + istem ~5-9 bin token eder. Ilk kelime canlida 5 saniyeyi asarsa 15'e indirilebilir.
ANSWER_CHUNKS = max(1, _number("CHATBOT_ANSWER_CHUNKS", 20))
# Ayni belgenin art arda gelen kanit parcalari metindeki sirasiyla tek kanitta birlesir
# (core/chatbot.py _join_consecutive_parts). Kapatmak icin CHATBOT_JOIN_CONSECUTIVE_PARTS=0.
JOIN_CONSECUTIVE_PARTS = _flag("CHATBOT_JOIN_CONSECUTIVE_PARTS", True)
# Ollama'nin varsayilan baglami 4096 token; uzun kanitta istem kesiliyordu (CHECKPOINT.md).
# 20 kanit parcasiyla istem ~8-10 bin token (Turkce ~3 karakter/token); 8192 kesiyordu.
ANSWER_NUM_CTX = _number("CHATBOT_ANSWER_NUM_CTX", 16384)
JUDGE_NUM_CTX = _number("CHATBOT_JUDGE_NUM_CTX", 16384)
# Butun belge okuma (core/whole_documents.py): acikken bulunan parcalar belgeye gore toplanir ve ilk belgeler butun
# verilir. Varsayilan kapali; olcumde daha iyi cikarsa acilir. Istem ~2 kat buyur: dakikalik token siniri icin
# CHATBOT_LLM_RPM 9'a indirilir.
WHOLE_DOCUMENTS = _flag("CHATBOT_WHOLE_DOCUMENTS", False)
WHOLE_DOCUMENT_COUNT = max(1, _number("CHATBOT_WHOLE_DOCUMENT_COUNT", 6))
WHOLE_DOCUMENT_CHARS = _number("CHATBOT_WHOLE_DOCUMENT_CHARS", 12000)
WHOLE_TOTAL_CHARS = _number("CHATBOT_WHOLE_TOTAL_CHARS", 60000)
LLM_TIMEOUT_SECONDS = _number("CHATBOT_LLM_TIMEOUT", 300)
# Yalnizca LLM_PROVIDER=openai, akan cevap: servisten bu kadar saniye hic veri gelmezse istek birakilip yeniden
# denenir. Olagan ilk parca 1-6 sn'de gelir; canli olcumde (30 Ara) sessiz kalan bir istek ogrenciyi 66 sn bekletti.
LLM_STREAM_SILENCE_SECONDS = _number("CHATBOT_LLM_STREAM_SILENCE", 15)
# Yalnizca LLM_PROVIDER=openai: kota (429) hatasinda kac kez yeniden denenecegi.
LLM_MAX_RETRIES = _number("CHATBOT_LLM_MAX_RETRIES", 2)
# Gecici sunucu hatasinda (5xx, baglanti) kac kez yeniden denenecegi ve ilk bekleme (saniye; her denemede ikiye
# katlanir, en fazla 30 sn): 2 + 4 + 8. Kotadan ayri: canli olcumde (30 Ara) 2 + 4 sn yetmedi, 27 sorunun 2'si
# cevapsiz kaldi; kotada ise cok denemek yalniz istek harcar.
LLM_SERVER_RETRIES = _number("CHATBOT_LLM_SERVER_RETRIES", 3)
LLM_RETRY_BASE_SECONDS = _number("CHATBOT_LLM_RETRY_BASE_SECONDS", 2)
# Kota (429) sonrasi ilk bekleme (saniye; her denemede ikiye katlanir). Gemini'nin dakikalik
# siniri 2-4 sn'de acilmiyordu (K2, 24 Ara: 10 soru bu yuzden cevapsiz kaldi).
LLM_QUOTA_WAIT_SECONDS = _number("CHATBOT_LLM_QUOTA_WAIT_SECONDS", 10)
# Bir sorunun LLM icin toplam bekleyebilecegi sure (sira + yeniden deneme). Asilacaksa beklemeden
# "su an yogunluk var" cevabi verilir; ogrenci belirsiz sure beklemez.
LLM_MAX_WAIT_SECONDS = _number("CHATBOT_LLM_MAX_WAIT_SECONDS", 25)
# Dakikada en fazla kac LLM istegi gonderilsin (yalniz LLM_PROVIDER=openai). 0 = sinir yok.
# Gemini ucretsiz katmaninin dakikalik sinirinin biraz altinda tutulur; 429 hic alinmaz.
LLM_REQUESTS_PER_MINUTE = _number("CHATBOT_LLM_RPM", 12)

# --- Arama ---
# Dusuk donanimda kapatilabilir: daha hizli, hit@5 ~8 puan dusuk.
ENABLE_RERANKER = _flag("CHATBOT_ENABLE_RERANKER", True)

# Vektor arama nerede yapilsin:
#   light  -> ONNX (int8) sorgu gommesi + numpy belge vektorleri (core/light_search.py); torch gerekmez
#   chroma -> sentence-transformers + ChromaDB (eski yol)
#   auto   -> light dosyalari varsa light, yoksa chroma
VECTOR_BACKEND = _text("CHATBOT_VECTOR_BACKEND", "auto").lower()
# Hafif aramada ONNX Runtime ayarlari. 0 = cekirdek sayisi kadar is parcacigi.
# Optimizasyon: all (varsayilan) | extended | basic | none. Bellek olcumleri tests/memory_profile.py ile.
ONNX_THREADS = _number("CHATBOT_ONNX_THREADS", 0)
ONNX_OPTIMIZATION = _text("CHATBOT_ONNX_OPTIMIZATION", "all").lower()
# auto: ORT bicimi varsa onu kullan (daha az bellek) | onnx: ONNX dosyasini kullan
ONNX_FORMAT = _text("CHATBOT_ONNX_FORMAT", "auto").lower()
ONNX_PREPACKING = _flag("CHATBOT_ONNX_PREPACKING", True)

# Aramadan once soruyu LLM ile duzgun Turkceye cevirir (gundelik dil, yazim hatasi). Her soruda +1 LLM cagrisi.
# Varsayilan kapali: Katman 3 olcumunde etkisi gorulunce acilacak.
QUERY_REWRITE = _flag("CHATBOT_QUERY_REWRITE", False)
# Sohbetin ikinci ve sonraki mesajlari aramadan once tek kisa LLM cagrisiyla kendi basina anlasilir soruya
# cevrilir ("peki bitince yapsam" -> "Yaz okulu bitince staj yapabilir miyim?"). Ilk soruya dokunmaz (K2 ayni).
# Hata, kota ya da zaman asiminda eski yol (kelime kurallari) kullanilir. Takip basina +1 LLM cagrisi.
FOLLOW_UP_REWRITE = _flag("CHATBOT_FOLLOW_UP_REWRITE", True)
FOLLOW_UP_REWRITE_TIMEOUT = float(_text("CHATBOT_FOLLOW_UP_REWRITE_TIMEOUT", "10"))
# Belgeler Turkce oldugu icin Ingilizce soru yalniz arama icin LLM'e Turkceye cevirtilir.
# Yalniz Ingilizce soruda +1 LLM cagrisi; Turkce sorulari etkilemez. Kota darsa 0 yapilabilir.
TRANSLATE_ENGLISH = _flag("CHATBOT_TRANSLATE_ENGLISH", True)

# --- API ---
CORS_ORIGINS = _items("CHATBOT_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
# Soru siniri (core/limits.py): tarayici basina ve internet adresi basina. 0 = o sinir kapali.
# Gemini'nin ucretsiz kotasi gunde 500 istek; adres siniri tek yerden gelenin hepsini bitirmesini onler.
BROWSER_QUESTIONS_PER_MINUTE = _number("CHATBOT_BROWSER_QUESTIONS_PER_MINUTE", 5)
BROWSER_QUESTIONS_PER_DAY = _number("CHATBOT_BROWSER_QUESTIONS_PER_DAY", 40)
NETWORK_QUESTIONS_PER_MINUTE = _number("CHATBOT_NETWORK_QUESTIONS_PER_MINUTE", 20)
NETWORK_QUESTIONS_PER_DAY = _number("CHATBOT_NETWORK_QUESTIONS_PER_DAY", 300)
# Yonetim paneli sifresi (core/admin.py). Bos ya da 12 karakterden kisaysa panel kapali kalir.
ADMIN_PASSWORD = _text("CHATBOT_ADMIN_PASSWORD", "")
# Kullanici geri bildirimlerinin SQLite dosyasi (core/feedback.py). Docker'da var/ bir birime baglanir.
FEEDBACK_DB_PATH = _text("CHATBOT_FEEDBACK_DB", str(ROOT_DIR / "var" / "feedback.db"))
# Sabah duyuru taramasinin sonucu (core/duyurular.py). Bos birakilirsa duyurular kapali kalir.
ANNOUNCEMENTS_URL = _text(
    "CHATBOT_ANNOUNCEMENTS_URL", "https://raw.githubusercontent.com/numancirpan/Chatbot/duyuru-verisi/duyurular.json"
)
ANNOUNCEMENTS_PATH = _text("CHATBOT_ANNOUNCEMENTS_FILE", str(ROOT_DIR / "var" / "duyurular.json"))
