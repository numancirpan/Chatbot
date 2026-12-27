"""Belge aramasi gerektirmeyen mesajlar ve cevabin uslubu: selam, tesekkur, duygu, kriz.

Buradaki her sey sabit metindir; dil modeline ek istek gitmez ve cevabin bilgisine dokunulmaz.
Duygu yalniz o anki cevabin basina bir cumle ekler; hicbir yere kaydedilmez.
"""

import re
from typing import Dict, Optional

from core.prompts import normalize_language
from core.text import normalize_text


CASUAL_TEXTS = {
    "tr": {
        "greeting": (
            "Merhaba, buradayım. Staj, ders kaydı, sınavlar, belgeler ve mevzuat gibi öğrenci işleri konularında "
            "resmî kaynaklara dayanarak yardımcı olabilirim. Ne öğrenmek istersiniz?"
        ),
        "thanks": "Rica ederim, her zaman. Aklınıza takılan başka bir şey olursa buradayım.",
        "identity": (
            "Ben öğrenci işleri konularında yardımcı olmak için geliştirilmiş bir yapay zekâ asistanıyım. "
            "Resmî belgelerde dayanak bulursam açıkça cevap veririm, bulamazsam tahmin etmek yerine bunu söylerim."
        ),
        "mood": (
            "Bunu duyduğuma üzüldüm, zor bir gün gibi görünüyor. Öğrenci işleriyle ilgili sizi zorlayan bir şey "
            "varsa yazın, beraber adım adım bakalım."
        ),
        "off_topic": (
            "Bu soru öğrenci işleri kapsamımın dışında kalıyor. Staj, ders kaydı, sınavlar, belgeler, yaz okulu "
            "ya da mevzuat hakkında bir sorunuz varsa resmî kaynaklara dayanarak yardımcı olabilirim."
        ),
    },
    "en": {
        "greeting": (
            "Hello, I am here. I can help with Düzce University student affairs topics such as internships, "
            "course registration, exams, documents and regulations, based on the official sources. "
            "What would you like to know?"
        ),
        "thanks": "You are welcome. If anything else comes to mind, I am here.",
        "identity": (
            "I am an AI assistant built to help with student affairs processes. When I find a basis in the "
            "official documents I answer clearly; when I do not, I say so instead of guessing."
        ),
        "mood": (
            "I am sorry to hear that, it sounds like a hard day. If something about student affairs is weighing "
            "on you, write it here and we can go through it step by step."
        ),
        "off_topic": (
            "This question is outside my student affairs scope. I can still help with internships, course "
            "registration, exams, documents, summer school or regulations, based on the official sources."
        ),
    },
}


# Kendine zarar verme ya da intihar. Sabit cevap: belge aranmaz, dil modeline gitmez.
# Bilgilerin kaynagi (27 Aralik 2026'da okundu):
#   birim: https://www.duzce.edu.tr/sayfa/bf46/pskolojk-dansma-ve-rehberlk-brm ("Son güncelleme: 11 Ekim 2026")
#   112:   https://giresuniasb.saglik.gov.tr/TR-20759/hangi-durumlarda-112-aranmalidir.html ("İntihar girişimi")
CRISIS_TEXTS = {
    "tr": (
        "Bunu yazdığınız için teşekkür ederim. Çok zor bir andan geçiyor olabilirsiniz ve bununla tek başınıza "
        "kalmak zorunda değilsiniz.\n\n"
        "**Siz ya da bir yakınınız şu an tehlikedeyse lütfen hemen 112'yi arayın** ya da en yakın acil servise "
        "gidin. Güvendiğiniz birine şimdi haber verin ve yanınızda kalmasını isteyin.\n\n"
        "Üniversitemizde konuşabileceğiniz yer Psikolojik Danışma ve Rehberlik Birimi:\n"
        "- Telefon: 0380 542 11 16, dahili 1351 ya da 1378\n"
        "- E-posta: sksrehberlik@duzce.edu.tr\n"
        "- Yer: Rektörlük Binası, 1. kat (hafta içi 08.30-17.00)\n\n"
        "Ben bir yapay zekâ asistanıyım, bir insanın verebileceği desteği veremem. Lütfen bu kişilerden birine ulaşın."
    ),
    "en": (
        "Thank you for writing this. You may be going through a very hard moment, and you do not have to face it "
        "alone.\n\n"
        "**If you or someone close to you is in danger right now, please call 112 immediately** or go to the "
        "nearest emergency department. Tell someone you trust now and ask them to stay with you.\n\n"
        "At our university you can talk to the Psychological Counselling and Guidance Unit:\n"
        "- Phone: 0380 542 11 16, extension 1351 or 1378\n"
        "- E-mail: sksrehberlik@duzce.edu.tr\n"
        "- Place: Rectorate Building, 1st floor (weekdays 08:30-17:00)\n\n"
        "I am an AI assistant and cannot give the support a person can. Please reach out to one of them."
    ),
}

CRISIS_SOURCE = {
    "kategori": "Destek",
    "baslik": "Psikolojik Danışma ve Rehberlik Birimi",
    "url": "https://www.duzce.edu.tr/sayfa/bf46/pskolojk-dansma-ve-rehberlk-brm",
    "kaynak_no": 1,
}

# Normallestirilmis metinde aranir (kucuk harf, Turkce harfsiz). "intihal" (kopya) buraya girmez.
# Gunluk abartilar da girmez: "yorgunluktan olduk", "bu sinav beni oldurecek", "kendimi oldurdum calismaktan".
_CRISIS = re.compile(
    r"\bintihar"
    r"|\bolmek ist|\bolmeyi (?:ist|dusun)|\bolsem\b(?! (?:de|da|bile)\b)|\bolsem de kurtul|\bolup kurtul"
    # "Yurtta / oda arkadasimla yasamak istemiyorum" barinma sorusudur; -da ve -la ekli kelimeden sonra sayilmaz.
    r"|(?<!d[ae] )(?<!t[ae] )(?<!l[ae] )\byasamak istemiyorum|\bboyle yasamak istemiyorum"
    # Dolayli sozler
    r"|\bher seye son ver|\bdogmasaydim\b|\bdogmamis ol|\b(?:yasamaktan|hayattan) (?:cok )?(?:biktim|yoruldum|bezdim|usandim)"
    r"|\b(?:bir daha|hic) (?:hic )?uyanma(?:mak|sam|yayim)\b|\byok olmak ist|\bbu dunyadan (?:gitmek|gocup)"
    r"|\byasamak icin (?:hicbir |bir )?(?:neden|sebep)|\byasamanin (?:bir )?anlami"
    r"|\bhayatim(?:a|i) son|\bcanima kiy|\bkendime (?:bir )?zarar|\bkendimi (?:oldurmek|oldurece|oldurmeyi|asaca|asmak)"
    r"|\bbilek(?:ler)?imi kes|\bbilegimi kes"
    r"|\bsuicid|\bkill(?:ing)? myself|\b(?:want to|wanna) die\b|\bend(?:ing)? my life"
    # "I hurt myself during the internship" is kazasidir (sigorta sorusu); yalniz niyet ya da suren durum sayilir.
    r"|\b(?:harm|harming|hurting|cutting) myself|\b(?:to|wanna|ll) (?:hurt|cut) myself|\bself harm"
    r"|\b(?:was|were) never born\b|\bnever been born\b|\bbetter off (?:dead|without me)\b|\bend it all\b"
    r"|\bno reason to live\b|\bdon ?t want to (?:be alive|exist)\b"
    r"|\bdon ?t want to live(?! (?:in|at|on|with|here|there)\b)"
)


def is_crisis(query: str) -> bool:
    """Mesaj kendine zarar verme ya da intihardan soz ediyor mu? Suphede kalinca evet demek daha guvenli."""
    return bool(_CRISIS.search(normalize_text(query)))


def crisis_response(query: str, language: str = "tr") -> Optional[str]:
    return CRISIS_TEXTS[normalize_language(language)] if is_crisis(query) else None


# Duygu: cevabin basina gelen tek cumle. Bilgi ve soz icermez ("hallolur" denmez).
FEELING_TEXTS = {
    "tr": {
        "stres": "Bunun sizi zorladığını anlıyorum.",
        "uzuntu": "Bunu yaşadığınız için üzgünüm.",
        "kizginlik": "Bu durumun can sıkıcı olduğunu anlıyorum.",
    },
    "en": {
        "stres": "I understand that this is stressful for you.",
        "uzuntu": "I am sorry you are going through this.",
        "kizginlik": "I understand that this is frustrating.",
    },
}

_FEELINGS: Dict[str, "re.Pattern[str]"] = {
    "kizginlik": re.compile(
        r"\b(?:sinirliyim|sinir oldum|sinirlendim|kizginim|biktim|usandim|rezalet)\b"
        r"|\bkimse (?:cevap vermiyor|ilgilenmiyor|yardim etmiyor)\b"
        r"|\b(?:frustrated|frustrating|angry|fed up)\b"
    ),
    "uzuntu": re.compile(
        r"\b(?:uzgunum|uzuluyorum|uzuldum|mahvoldum|caresizim|canim sikildi|canim (?:cok )?sikkin)\b"
        r"|\bmoralim (?:cok )?boz\w*|\b(?:aglamak istiyorum|agliyorum)\b"
        r"|\bi am (?:so |very |really )?(?:sad|upset|devastated)\b|\bi m (?:so |very |really )?(?:sad|upset|devastated)\b"
    ),
    "stres": re.compile(
        r"\b(?:stresliyim|stresteyim|strese girdim|kaygiliyim|kaygilaniyorum|endiseliyim|endiseleniyorum)\b"
        r"|\b(?:panikledim|panik oldum|panik yapiyorum|korkuyorum|bunaldim|bunaliyorum|yoruldum|tukendim)\b"
        r"|\b(?:delirecegim|delirmek uzereyim|kafayi yiyecegim|dayanamiyorum)\b"
        r"|\b(?:stressed|anxious|overwhelmed|panicking|exhausted)\b|\bi (?:am|m) (?:so |very |really )?(?:worried|scared)\b"
    ),
}


def feeling(query: str) -> Optional[str]:
    normalized = normalize_text(query)
    return next((kind for kind, pattern in _FEELINGS.items() if pattern.search(normalized)), None)


def feeling_sentence(query: str, language: str = "tr") -> Optional[str]:
    kind = feeling(query)
    return FEELING_TEXTS[normalize_language(language)][kind] if kind else None


_GREETINGS = {"merhaba", "merhabalar", "selam", "selamlar", "hey", "naber", "nasilsin", "nasilsiniz", "hello", "hi"}
_THANKS = {"tesekkur", "tesekkurler", "sagol", "sagolun", "eyvallah", "thanks", "thank"}
# Selamin yaninda gecince mesaji soru yapmayan kelimeler. Bunlarin disinda bir kelime
# varsa ("selam çift anadal şartı nedir") mesaj sorudur ve belgelerde aranir.
_FILLER = {
    "aleykum", "aksamlar", "asistan", "bana", "ben", "bir", "biraz", "bot", "canim", "cok", "da", "de", "ederim",
    "ederiz", "eder", "edebilir", "geceler", "gelsin", "gunaydin", "gunler", "herkese", "hocam", "icin", "ilgin",
    "istiyorum", "iyi", "iyiyim", "kolay", "misin", "misiniz", "ne", "haber", "olur", "orada", "orda", "sana", "sen",
    "size", "siz", "sey", "sorabilir", "soracagim", "soracaktim", "sormak", "soru", "sorum", "sorular", "sorularim",
    "miyim", "tamam", "tamamdir", "tekrar", "super", "harika", "var", "ve", "yardim", "yardimci", "yardimin",
    "yardimlarin", "yardiminiz", "oldu", "anladim", "gercekten", "kardesim", "you", "very", "much", "so", "a", "lot",
    "there", "for", "your", "the", "help", "can", "i", "ask", "have", "question", "how", "are", "ok", "okay",
}
_ACADEMIC = {
    "staj", "ders", "kayit", "obs", "sinav", "final", "but", "mazeret", "mezun", "diploma", "belge", "transkript",
    "harc", "akts", "yaz", "okulu", "cap", "yandal", "disiplin", "burs", "askerlik", "yatay", "gecis",
}
_OFF_TOPIC = {
    "hava", "film", "dizi", "futbol", "mac", "borsa", "dolar", "euro", "bitcoin", "python", "kod", "programlama",
    "siyaset", "haber", "yemek", "tarif", "muzik",
}
_IDENTITY = ("sen kimsin", "ne yapabilirsin", "kimsin", "chatbot musun", "asistan misin")
_QUESTION_WORDS = {
    "nasil", "ne", "neler", "nedir", "neden", "niye", "nicin", "kac", "kim", "kime", "kimden", "hangi", "nerede",
    "nereden", "nereye", "mi", "mu", "miyim", "muyum", "midir", "mudur", "istiyorum", "lazim", "gerekiyor",
    "what", "how", "when", "where", "which", "who", "why", "can", "should", "do", "does", "is", "will",
}


def _only_feeling(query: str) -> bool:
    """Duygu var ama soru yok: "çok yoruldum". Duygu ifadesi cikarilinca soru kelimesi kalmiyorsa."""
    normalized = normalize_text(query)
    matched = False
    for pattern in _FEELINGS.values():
        normalized, count = pattern.subn(" ", normalized)
        matched = matched or count > 0
    return matched and "?" not in query and not set(normalized.split()) & _QUESTION_WORDS


def _casual_kind(query: str) -> Optional[str]:
    normalized = normalize_text(query)
    tokens = set(normalized.split())
    if _only_feeling(query):
        return "mood"
    if tokens & _ACADEMIC:
        return None
    if tokens & _GREETINGS and tokens <= _GREETINGS | _FILLER:
        return "greeting"
    # "Hepsi için teşekkürler" soru degildir, "teşekkürler, peki GANO nasıl hesaplanır" sorudur.
    if tokens & _THANKS and "?" not in query and not tokens & (_QUESTION_WORDS | {"peki"}):
        return "thanks"
    if any(marker in normalized for marker in _IDENTITY):
        return "identity"
    if tokens & _OFF_TOPIC:
        return "off_topic"
    return None


def build_casual_response(query: str, language: str = "tr") -> Optional[str]:
    kind = _casual_kind(query)
    return CASUAL_TEXTS[normalize_language(language)][kind] if kind else None
