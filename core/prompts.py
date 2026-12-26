"""LLM ile ilgili sabit metinler ve cevap bicimi: sistem cevaplari, JSON semalari, istemler, cevap ve atif ayiklama."""

import json
import re
from typing import List, Optional

from core.text import normalize_text


LLM_UNAVAILABLE_TEXT = (
    "Şu anda cevap üreten dil modeline ulaşılamıyor. "
    "Sorunuzla en ilgili resmi kaynaklar aşağıda listelenmiştir."
)

# Gemini'nin dakikalik siniri dolu ve bekleme ust siniri asiliyorsa (core/llm.py RateGate).
LLM_BUSY_TEXT = (
    "Şu anda çok sayıda soru geldiği için cevap yazılamadı. Lütfen bir dakika sonra tekrar sorun. "
    "Sorunuzla en ilgili resmi kaynaklar aşağıda listelenmiştir."
)


# Gemini'nin GUNLUK kotasi dolduysa (HTTP 429, quotaId ...PerDay...). Ayni gun beklemek ise yaramaz.
# {time}: kotanin yenilendigi Turkiye saati (daily_quota_reset_hour; TR "11.00", EN "11:00").
LLM_QUOTA_DAILY_TEXT = (
    "Bugünlük cevap yazma sınırımız doldu, bu yüzden şu anda cevap veremiyoruz. "
    "Lütfen Türkiye saatiyle {time} sonrasında tekrar deneyin. "
    "Sorunuzla en ilgili resmi kaynaklar aşağıda listelenmiştir."
)


def _us_dst(day: "datetime.date") -> bool:
    """ABD yaz saati: Mart'in ikinci pazarindan Kasim'in ilk pazarina kadar (saat dilimi veritabani gerekmez)."""
    import datetime

    march = datetime.date(day.year, 3, 8)
    start = march + datetime.timedelta(days=(6 - march.weekday()) % 7)
    november = datetime.date(day.year, 11, 1)
    end = november + datetime.timedelta(days=(6 - november.weekday()) % 7)
    return start <= day < end


def daily_quota_reset_hour(now: "datetime.datetime | None" = None) -> int:
    """Gemini'nin gunluk kotasi Pasifik saatiyle gece yarisi yenilenir; Turkiye (UTC+3) karsiligi.

    Kis: 11.00, ABD yaz saatinde (Mart-Kasim): 10.00. Saat sabit yazilsa Mart'ta yanlis kalirdi.
    """
    import datetime

    now = now or datetime.datetime.now(datetime.timezone.utc)
    pacific = now.astimezone(datetime.timezone(datetime.timedelta(hours=-8)))
    return 10 if _us_dst(pacific.date()) else 11


NO_ANSWER_TEXT = (
    "Bu konuda resmi belgelerde bilgiye ulaşılamadım. "
    "Lütfen Öğrenci İşleri birimi ile iletişime geçiniz."
)


SCOPE_CLARIFICATION_TEXT = (
    "Bu bilgi bölüm veya fakülteye göre değişebilmektedir. "
    "Lütfen bölüm/program belirterek tekrar sorunuz."
)


# Arayuz Ingilizce secildiyse (ya da soru Ingilizceyse) cevap ve sabit metinler Ingilizce olur.
# Belgeler Turkce kalir: arama Turkce belgelerde yapilir, belge basliklari cevrilmez.
NO_ANSWER_TEXT_EN = (
    "I could not find this information in the official documents. "
    "Please contact the Student Affairs Office."
)

ANSWER_TEXTS = {
    "tr": {
        "greeting": "Sayın öğrencimiz,",
        "no_answer": NO_ANSWER_TEXT,
        "scope": SCOPE_CLARIFICATION_TEXT,
        "scope_not_found": (
            "Belirttiğiniz bölüm veya program için açık ve doğrudan bir resmi dayanak bulamadım. "
            "Yanlış yönlendirmemek için kesin bir cevap veremiyorum."
        ),
        "llm_unavailable": LLM_UNAVAILABLE_TEXT,
        "llm_busy": LLM_BUSY_TEXT,
        "llm_quota_daily": LLM_QUOTA_DAILY_TEXT,
        "sources_label": "Dayanak",
        "status_search": "Resmi kaynaklarda aranıyor",
        "status_write": "Cevap yazılıyor",
        "status_wait": "Yoğunluk var, cevap yaklaşık {seconds} saniye içinde yazılmaya başlayacak",
    },
    "en": {
        "greeting": "Dear student,",
        "no_answer": NO_ANSWER_TEXT_EN,
        "scope": (
            "This information may differ by department or faculty. "
            "Please ask again and mention your department or program."
        ),
        "scope_not_found": (
            "I could not find a clear official source for the department or program you mentioned. "
            "To avoid misleading you, I cannot give a definite answer."
        ),
        "llm_unavailable": (
            "The language model that writes answers cannot be reached right now. "
            "The official sources most relevant to your question are listed below."
        ),
        "llm_busy": (
            "Too many questions are coming in right now, so the answer could not be written. "
            "Please ask again in a minute. The official sources most relevant to your question are listed below."
        ),
        "llm_quota_daily": (
            "Our daily limit for writing answers has been reached, so we cannot answer right now. "
            "Please try again after {time} Türkiye time. The official sources most relevant to your question are listed below."
        ),
        "sources_label": "Sources",
        "status_search": "Searching the official sources",
        "status_write": "Writing the answer",
        "status_wait": "The service is busy, the answer will start in about {seconds} seconds",
    },
}

ENGLISH_HINT_WORDS = {
    "the", "what", "how", "when", "where", "which", "who", "why", "is", "are", "can", "could",
    "do", "does", "did", "my", "i", "for", "of", "to", "and", "in", "should", "will", "there", "much", "many",
}


def normalize_language(language: Optional[str]) -> str:
    return "en" if str(language or "").strip().lower().startswith("en") else "tr"


_TURKISH_LETTERS = re.compile(r"[çğıöşüÇĞİÖŞÜ]")


def _english_hints(query: str) -> int:
    # \w: [a-z] ile bolununce Turkce "için" kelimesi "i" ve "in" diye iki Ingilizce kelime sayilir.
    words = re.findall(r"\w+", str(query or "").lower())
    return sum(1 for word in words if word in ENGLISH_HINT_WORDS)


def looks_english(query: str) -> bool:
    """Arayuz dili verilmediginde: soru Ingilizce mi? Turkce harf yoksa ve en az iki Ingilizce
    ishlev kelimesi varsa evet ("Is the internship mandatory?"). "staj kac gun" gibi
    Turkce harfsiz Turkce sorular bu kelimeleri tasimaz."""
    return not _TURKISH_LETTERS.search(str(query or "")) and _english_hints(query) >= 2


def needs_turkish_search(query: str, answer_language: str) -> bool:
    """Belgeler Turkce: soru aramadan once Turkceye cevrilmeli mi?

    Ingilizce islev kelimeleri varsa evet; "Düzce" gibi Turkce bir ad gecmesi bunu degistirmez.
    Ingilizce arayuzde Turkce harfsiz kisa sorular da ("summer school ECTS limit") cevrilir.
    Ingilizce arayuzde Turkce yazilmis soru cevrilmez.
    """
    if _english_hints(query) >= 2:
        return True
    return answer_language == "en" and not _TURKISH_LETTERS.search(str(query or ""))


FALLBACK_PATTERNS = [
    "Bu konuda resmi belgelerde bilgiye ulaşılamadım. Lütfen Öğrenci İşleri birimi ile iletişime geçiniz.",
    "Bu konuda resmi belgelerde bilgiye ulasilamadim. Lutfen Ogrenci Isleri birimi ile iletisime geciniz.",
    NO_ANSWER_TEXT_EN,
]


REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"sorgu": {"type": "string"}},
    "required": ["sorgu"],
}


REWRITE_PROMPT = """Bir üniversite öğrenci işleri arama sistemine gelen soruyu, resmi yönetmeliklerde aramaya uygun hale getir.

Kurallar:
- Yazım hatalarını ve günlük dili düzelt, kısaltmaları aç (ör. "but" -> "bütünleme", "gno" -> "genel not ortalaması").
- Soru İngilizceyse Türkçeye çevir; terimlerin Türkiye'deki üniversitelerde kullanılan karşılığını yaz (ör. "ECTS" -> "AKTS", "GPA" -> "genel not ortalaması", "double major" -> "çift anadal").
- Sorunun anlamını değiştirme, cevap yazma, yeni bilgi ekleme.
- "o", "bu", "peki onu" gibi göndermeleri önceki sorulara bakarak açık yaz.
- Tek bir Türkçe soru döndür.

Önceki sorular:
{history}

Soru: {query}"""


ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "alinti": {"type": "array", "items": {"type": "string"}},
        "cevap": {"type": "string"},
    },
    "required": ["alinti", "cevap"],
}


def extract_final_answer(raw: str) -> str:
    """JSON {alinti, cevap} ciktisindan cevabi alir. Alinti yoksa cevap ne derse desin kanit yok sayilir."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw.strip()
    quotes = [q for q in data.get("alinti", []) if isinstance(q, str) and q.strip() and q.strip().lower() != "yok"]
    if not quotes:
        return NO_ANSWER_TEXT
    return str(data.get("cevap", "")).strip() or NO_ANSWER_TEXT


CITATION_PATTERN = re.compile(r"\[\s*Kaynak\s*(\d+)\s*\]", re.IGNORECASE)


class AnswerStreamReader:
    """Akan JSON ciktisindan "cevap" alaninin metnini, geldikce cikarir.

    Model once {"alinti": [...], sonra "cevap": "..." yazar. Bu sinif gelen parcalari biriktirir;
    "cevap" degerinin baslangicini bulunca yeni gelen harfleri (JSON kacislari cozulmus olarak)
    dondurur. Son cevap yine extract_final_answer ile butun metinden uretilir; bu yalnizca
    ekranda yazilirken gostermek icindir.
    """

    _ESCAPES = {"n": "\n", "t": "\t", "r": "", '"': '"', "\\": "\\", "/": "/", "b": "", "f": ""}

    def __init__(self):
        self.buffer = ""
        self.position = None  # "cevap" degerinin ilk harfinin konumu
        self.done = False

    def feed(self, chunk: str) -> str:
        self.buffer += chunk
        if self.done:
            return ""
        if self.position is None:
            match = re.search(r'"cevap"\s*:\s*"', self.buffer)
            if not match:
                return ""
            self.position = match.end()
        out = []
        i = self.position
        while i < len(self.buffer):
            char = self.buffer[i]
            if char == "\\":
                if i + 1 >= len(self.buffer):
                    break  # kacis yarim kaldi; sonraki parcayi bekle
                code = self.buffer[i + 1]
                if code == "u":
                    if i + 6 > len(self.buffer):
                        break
                    try:
                        out.append(chr(int(self.buffer[i + 2 : i + 6], 16)))
                    except ValueError:
                        pass
                    i += 6
                    continue
                out.append(self._ESCAPES.get(code, code))
                i += 2
                continue
            if char == '"':
                self.done = True
                i += 1
                break
            out.append(char)
            i += 1
        self.position = i
        return "".join(out)


def extract_cited_indexes(raw: str, answer: str = "") -> List[int]:
    """LLM ciktisindaki [Kaynak n] etiketlerini ilk gorulme sirasiyla dondurur.

    Once alintilara (her alinti kanit numarasiyla biter), sonra cevap metnine bakilir.
    """
    texts: List[str] = []
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            texts += [q for q in data.get("alinti", []) if isinstance(q, str)]
    except (json.JSONDecodeError, TypeError):
        texts.append(raw or "")
    texts.append(answer or "")
    indexes: List[int] = []
    for text in texts:
        for match in CITATION_PATTERN.finditer(text):
            index = int(match.group(1))
            if index not in indexes:
                indexes.append(index)
    return indexes


CASUAL_EN = {
    "greeting": (
        "Hello, I am here. I can help with Düzce University student affairs topics such as internships, "
        "course registration, exams, documents and regulations, based on the official sources."
    ),
    "thanks": "You are welcome. For your next question we can look at the sources together.",
    "identity": (
        "I am an AI assistant built to help with student affairs processes. When I find a basis in the "
        "official documents I answer clearly; when I do not, I say so instead of guessing."
    ),
    "mood": (
        "That sounds hard. Taking a breath and splitting the problem into small parts may help. "
        "If you like, we can work through the student affairs part step by step."
    ),
    "off_topic": (
        "This question is outside my student affairs scope. I can still help with internships, course "
        "registration, exams, documents, summer school or regulations, based on the official sources."
    ),
}


def build_casual_response(query: str, language: str = "tr") -> Optional[str]:
    kind = _casual_kind(query)
    if kind is None:
        return None
    if normalize_language(language) == "en":
        return CASUAL_EN[kind]
    return CASUAL_TR[kind]


def _casual_kind(query: str) -> Optional[str]:
    normalized = normalize_text(query)
    tokens = set(normalized.split())

    academic_markers = {
        "staj",
        "ders",
        "kayit",
        "obs",
        "sinav",
        "final",
        "but",
        "mazeret",
        "mezun",
        "diploma",
        "belge",
        "transkript",
        "harc",
        "akts",
        "yaz",
        "okulu",
        "cap",
        "yandal",
        "disiplin",
        "burs",
        "askerlik",
        "yatay",
        "gecis",
    }
    if tokens & academic_markers:
        return None

    greetings = {"merhaba", "selam", "selamlar", "hey", "naber", "nasilsin", "hello", "hi"}
    thanks = {"tesekkur", "tesekkurler", "sagol", "sagolun", "eyvallah", "thanks"}
    identity_markers = ["sen kimsin", "ne yapabilirsin", "kimsin", "chatbot musun", "asistan misin"]
    off_topic_markers = {
        "hava",
        "film",
        "dizi",
        "futbol",
        "mac",
        "borsa",
        "dolar",
        "euro",
        "bitcoin",
        "python",
        "kod",
        "programlama",
        "siyaset",
        "haber",
        "yemek",
        "tarif",
        "muzik",
    }

    if normalized in greetings or tokens & greetings:
        return "greeting"
    if tokens & thanks or "thank you" in normalized:
        return "thanks"
    if any(marker in normalized for marker in identity_markers):
        return "identity"
    if any(marker in normalized for marker in ["canim sikildi", "moralim bozuk", "stresliyim", "yoruldum"]):
        return "mood"
    if tokens & off_topic_markers:
        return "off_topic"
    return None


CASUAL_TR = {
    "greeting": (
        "Merhaba, buradayim. Duzce Universitesi ogrenci isleriyle ilgili staj, ders kaydi, "
        "sinavlar, belgeler ve mevzuat konularinda resmi kaynaklara dayanarak yardimci olabilirim."
    ),
    "thanks": "Rica ederim, her zaman. Istersen bir sonraki sorunda birlikte kaynaga bakarak ilerleyebiliriz.",
    "identity": (
        "Ben ogrenci isleri sureclerinde yardimci olmak icin gelistirilmis bir yapay zeka asistanim. "
        "Resmi belgelerde dayanak buldugumda net cevap veririm; bulamazsam tahmin etmek yerine bunu acikca soylerim."
    ),
    "mood": (
        "Bunu duymak zor. Biraz nefes alip konuyu kucuk parcalara bolmek iyi gelebilir. "
        "Istersen ogrenci isleriyle ilgili takildigin kismi beraber sade sade cozebiliriz."
    ),
    "off_topic": (
        "Bu soru ogrenci isleri kapsamimin disinda kaliyor. Yine de burada kalip sana staj, ders kaydi, "
        "sinavlar, belgeler, yaz okulu veya mevzuat konularinda resmi kaynaklara dayanarak yardimci olabilirim."
    ),
}
