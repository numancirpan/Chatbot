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


_MONTHS_TR = ("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık")


def today_text(now: "datetime.datetime | None" = None) -> str:
    """Bugunun tarihi Turkiye saatiyle, isteme yazilir ("31 Aralık 2026"). Yokken model gecmis duyurunun
    tarihini gelecekmis gibi, gecen yilin staj donemini de onumuzdeki donem diye yaziyordu (31 Ara)."""
    import datetime

    now = now or datetime.datetime.now(datetime.timezone.utc)
    local = now.astimezone(datetime.timezone(datetime.timedelta(hours=3)))
    return f"{local.day} {_MONTHS_TR[local.month - 1]} {local.year}"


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
    Turkce harfsiz Turkce sorular bu kelimeleri tasimaz.

    Uc ya da daha fazla Ingilizce islev kelimesi varsa Turkce harf olsa da Ingilizcedir: Ingilizce cumle icinde
    Turkce bir kisaltma ya da ad ("How do I apply for the double major program (ÇAP)?", "Düzce") soruyu Turkce
    yapmaz; once bu soruya Turkce cevap gidiyordu (29 Ara, Gemini'siz yol kontrolu)."""
    hints = _english_hints(query)
    if hints >= 3:
        return True
    return not _TURKISH_LETTERS.search(str(query or "")) and hints >= 2


_YES_NO_TR = re.compile(
    r"\b(?:mi|mu|midir|mudur|miyim|muyum|miyiz|muyuz|miydi|muydu|misin|musun|misiniz|musunuz)\b"
)
_YES_NO_EN = re.compile(r"^(?:is|are|am|can|could|do|does|did|will|would|should|may|must|has|have)\b")
_WH_WORDS = re.compile(r"\b(?:ne|neler|nedir|nasil|kac|hangi|nerede|nereden|nereye|kim|kime|neden|nicin)\b")


def asks_yes_no(question: str) -> bool:
    """Soru evet/hayir sorusu mu? "Ne zaman, yazın mı?" gibi baska bir sey de soran soru sayilmaz."""
    text = normalize_text(question)
    return bool(_YES_NO_EN.search(text)) or (bool(_YES_NO_TR.search(text)) and not _WH_WORDS.search(text))


def yes_no_line(question: str) -> str:
    """Evet/hayir sorusunda sorunun hemen ustune yazilan hatirlatma.

    Ayni kural istemin basindaki listede vardi, yine de 31 Ara testinde 71 evet/hayir sorusunun 26'sinda cevap evet ya da
    hayir ile baslamadi; birinde sorulan duruma hic deginilmeden yakin bir kural yazildi. Kisa model sona yakin kurala daha cok uyuyor.
    """
    if not asks_yes_no(question):
        return ""
    return (
        "Bu bir evet/hayır sorusu. \"cevap\" alanı cevabın dilinde \"Evet\", \"Hayır\" ya da \"Belgelerde ... geçmiyor\" ile "
        "başlasın, aynı cümlede koşul varsa koşulu söyle; gerekçe ve ayrıntı sonra gelsin. Kanıt sorulanı söylemiyorsa yakın bir "
        "kuralı cevap diye yazma; sonraki cümlede, kanıtta varsa, o hak ya da işlem yerine öğrencinin ne yapabileceğini yaz. "
        "Sorudaki kelimeyi başka bir konuda taşıyan cümleyi cevaba ekleme.\n\n"
    )


_WHO_TR = re.compile(r"\b(?:kim|kimler|kimlere|kime|kimin)\b")


def who_line(question: str) -> str:
    """"Kimler ...?" sorusunda sorunun hemen ustune yazilan hatirlatma.

    Yonetmelik ayni hakki birkac fikrada farkli sebep ve sinav icin duzenliyor; cevap bir fikranin sebebini obur fikranin
    sinavina baglayip ilk durumu atliyordu (mazeret sinavi sorusu, kosu 36 ve 37).
    """
    text = normalize_text(question)
    if not _WHO_TR.search(text) or not re.search(r"\b(?:girebil|basvurabil|yararlan|alabil|yapabil|katilabil|verilir|verilmez)", text):
        return ""
    return (
        "Soru kimlerin yapabildiğini soruyor. Kanıtın ilgili bütün fıkralarını oku ve her durumu (ör. sebep, sınav ya da işlem "
        "türü, öğrenci grubu) kendi sonucuyla ayrı cümlede yaz; bir fıkradaki sebebi öbür fıkranın sonucuna bağlama, "
        "hakkın tanınmadığı durumu da söyle.\n\n"
    )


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


FOLLOW_UP_SCHEMA = {
    "type": "object",
    "properties": {"yeni_konu": {"type": "boolean"}, "soru": {"type": "string"}},
    "required": ["yeni_konu", "soru"],
}


FOLLOW_UP_PROMPT = """Bir üniversite öğrenci işleri sohbetinde öğrencinin SON MESAJINI, önceki konuşmaya bakarak tek başına anlaşılır bir soruya çevir. Bu soru belgelerde arama yapmak için kullanılacak.

Kurallar:
- Son mesaj önceki konunun devamıysa "yeni_konu": false yaz. "soru" alanında konu (ör. yaz okulu, staj, ÇAP, bütünleme), ders ya da program ve öğrencinin daha önce söylediği kendi durumu (ör. "dersi daha önce aldım", "şartı sağlamıyorum") açıkça geçsin.
- Son mesaj önceki konuya ikinci bir iş ya da dönem ekliyorsa (ör. aynı sürede başka bir şey de yapmak) soruda İKİSİ de geçsin ve birlikte olup olamayacağı sorulsun.
- Sohbetin asıl sorusu (ilk sorulan izin, hak ya da sınav) cevaplanmadan öğrenci kendi durumunu anlatıyorsa, soru o durumla asıl soruyu yeniden sorsun.
- Öğrenci önceki sorusunu düzeltiyorsa (ör. "yok, vizeydi o") düzeltilmiş soruyu yaz.
- Son mesaj önceki konuyla ilgisiz yeni bir soruysa "yeni_konu": true yaz ve mesajı "soru" alanına aynen koy; mesaj İngilizceyse Türkçeye çevirerek koy (terimlerin Türkiye'deki üniversite karşılığıyla, ör. "GPA" -> "genel not ortalaması").
- Cevap yazma; asistanın cevaplarındaki bilgileri soruya ekleme. Yalnız öğrencinin ne sorduğunu tamamla.
- Tek bir Türkçe soru, en fazla 40 kelime.

Önceki konuşma:
{history}

Son mesaj: {query}"""


ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "alinti": {"type": "array", "items": {"type": "string"}},
        "cevap": {"type": "string"},
    },
    "required": ["alinti", "cevap"],
}


def broken_output(raw: str) -> bool:
    """JSON diye baslayip bozuk biten cikti: alinti yazilirken kesilmis, "cevap" alani hic gelmemis olabilir."""
    text = raw.strip()
    if not text.startswith("{"):
        return False
    try:
        return not isinstance(json.loads(text), dict)
    except json.JSONDecodeError:
        return True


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


# Yalniz butun belge okuma acikken isteme eklenir (settings.WHOLE_DOCUMENTS).
WHOLE_DOCUMENT_RULE = """- Kanıtlardaki her [Kaynak n] bir belgedir ve çoğunun metni bütündür; "[...]" atlanan yeri gösterir. Cevabı bulduğun maddenin öncesini ve sonrasını, aynı belgenin ilgili öbür maddelerini de oku: istisna, koşul, süre, sınır, teslim yeri ya da işlemin sonraki adımı orada yazıyorsa onu da "alinti"ya al ve cevapta söyle. Soruyla ilgisi olmayan maddeleri yazma.
"""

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
