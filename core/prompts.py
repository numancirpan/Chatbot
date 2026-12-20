"""LLM ile ilgili sabit metinler ve cevap bicimi: sistem cevaplari, JSON semalari, istemler, cevap ve atif ayiklama."""

import json
import re
from typing import List, Optional

from core.text import normalize_text


LLM_UNAVAILABLE_TEXT = (
    "Şu anda cevap üreten dil modeline ulaşılamıyor. "
    "Sorunuzla en ilgili resmi kaynaklar aşağıda listelenmiştir."
)


NO_ANSWER_TEXT = (
    "Bu konuda resmi belgelerde bilgiye ulaşılamadım. "
    "Lütfen Öğrenci İşleri birimi ile iletişime geçiniz."
)


SCOPE_CLARIFICATION_TEXT = (
    "Bu bilgi bölüm veya fakülteye göre değişebilmektedir. "
    "Lütfen bölüm/program belirterek tekrar sorunuz."
)


FALLBACK_PATTERNS = [
    "Bu konuda resmi belgelerde bilgiye ulaşılamadım. Lütfen Öğrenci İşleri birimi ile iletişime geçiniz.",
    "Bu konuda resmi belgelerde bilgiye ulasilamadim. Lutfen Ogrenci Isleri birimi ile iletisime geciniz.",
]


REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"sorgu": {"type": "string"}},
    "required": ["sorgu"],
}


REWRITE_PROMPT = """Bir üniversite öğrenci işleri arama sistemine gelen soruyu, resmi yönetmeliklerde aramaya uygun hale getir.

Kurallar:
- Yazım hatalarını ve günlük dili düzelt, kısaltmaları aç (ör. "but" -> "bütünleme", "gno" -> "genel not ortalaması").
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


def build_casual_response(query: str) -> Optional[str]:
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

    greetings = {"merhaba", "selam", "selamlar", "hey", "naber", "nasilsin"}
    thanks = {"tesekkur", "tesekkurler", "sagol", "sagolun", "eyvallah"}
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
        return (
            "Merhaba, buradayim. Duzce Universitesi ogrenci isleriyle ilgili staj, ders kaydi, "
            "sinavlar, belgeler ve mevzuat konularinda resmi kaynaklara dayanarak yardimci olabilirim."
        )
    if tokens & thanks:
        return "Rica ederim, her zaman. Istersen bir sonraki sorunda birlikte kaynaga bakarak ilerleyebiliriz."
    if any(marker in normalized for marker in identity_markers):
        return (
            "Ben ogrenci isleri sureclerinde yardimci olmak icin gelistirilmis bir yapay zeka asistanim. "
            "Resmi belgelerde dayanak buldugumda net cevap veririm; bulamazsam tahmin etmek yerine bunu acikca soylerim."
        )
    if any(marker in normalized for marker in ["canim sikildi", "moralim bozuk", "stresliyim", "yoruldum"]):
        return (
            "Bunu duymak zor. Biraz nefes alip konuyu kucuk parcalara bolmek iyi gelebilir. "
            "Istersen ogrenci isleriyle ilgili takildigin kismi beraber sade sade cozebiliriz."
        )
    if tokens & off_topic_markers:
        return (
            "Bu soru ogrenci isleri kapsamimin disinda kaliyor. Yine de burada kalip sana staj, ders kaydi, "
            "sinavlar, belgeler, yaz okulu veya mevzuat konularinda resmi kaynaklara dayanarak yardimci olabilirim."
        )
    return None
