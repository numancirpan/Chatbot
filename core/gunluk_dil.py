"""Ogrencinin gunluk sozu ile yonetmeligin sozu arasindaki kopru.

Ogrenci "okul kaç yılda bitmeli", "derslerimi saydırmak", "okuldan atılmak" der; yonetmelik ayni isleri "azami süre",
"ders muafiyeti", "ilişiği kesilir" diye yazar. Ortak kelime olmayinca dogru madde ilk 20'ye hic girmiyor, bot "bilgiye
ulaşılamadı" diyor ya da yakin bir maddeyi cevap yapiyordu (kosu 37, 1 Ocak: azami sure ve ders saydirma sorulari).

Burada yalniz soz karsiligi var, cevap yok: her satir, gunluk kaliptan yonetmeligin MADDE BASLIGINA gider. Maddeyi yine
arama bulur (basligi bu soze uyan maddeler once, core/chatbot.py _phrase_ranking). Bulunan ilk parcalar
listenin basini degistirmez; sondaki en zayif parcalarin yerine girer (core/bolum_yeri.py reserve_seats), bu yuzden zaten dogru calisan sorularin ilk siralari ayni kalir.
"""
from typing import List, Tuple

from core.text import normalize_text

SEATS = 2

# Bolumden bolume degisen isler: soz bir de yalniz bolumun ve fakultesinin belgelerinde aranir ("Hazırlık zorunlu mu?"
# sorusunda universitenin yonergesi geliyor, bolumun kendi hazirlik bilgisi gelmiyordu).
OWN_UNIT_PHRASES = {"hazırlık sınıfı zorunlu isteğe bağlı", "yaz okulu sonrası staj dönemi"}

# (kelime koku gruplari, aranacak yonetmelik sozu). Her gruptan en az bir kok, sorudaki bir kelimenin basinda gecmeli.
# Sonunda "$" olan kok tam kelimedir ("on$" yalniz "ön"; "önce" degil).
_BRIDGES: List[Tuple[Tuple[Tuple[str, ...], ...], str]] = [
    ((("yil", "sene"), ("kac", "fazla", "gec$", "kadar"), ("bitir", "bitme", "okuya", "mezun", "surer")),
     "öğrenim süresi ve ek sınavlar"),
    ((("sure",), ("kadar", "fazla", "kac", "cok"), ("okul", "universite", "lisans"), ("bitir", "bitme", "mezun")), "öğrenim süresi ve ek sınavlar"),
    ((("okul", "universite", "bolum", "mezuniyet"), ("uzar", "uzat", "uzadi", "uzama")),
     "öğrenim süresi ve ek sınavlar"),
    ((("saydir",),), "ders muafiyeti için başvurmak zorundadır derslerin başlama tarihinden"),
    ((("ders",), ("sayil", "sayar", "gecerli")), "ders muafiyeti için başvurmak zorundadır derslerin başlama tarihinden"),
    ((("yoklama",),), "derse devam"),
    ((("ders",), ("gitme", "gelme", "girme", "katilma")), "derse devam"),
    ((("not", "sinav", "kagid"), ("yanlis", "hatali", "yeniden", "itiraz")), "notlarda maddi hata ve sınav sonuçlarına itiraz"),
    ((("dondur",),), "kayıt dondurma"),
    ((("ara$",), ("ver",), ("okul", "universite", "egitim", "istiyor")), "kayıt dondurma"),
    ((("atil", "atar", "kovul"), ("okul", "universite")), "kayıt silme ve sildirme"),
    ((("alttan", "ustten"),), "ders yükü"),
    ((("ust$",), ("donem", "sinif", "yariyil"), ("ders",)), "ders yükü"),
    ((("kac",), ("ders", "kredi", "akts"), ("ortalama",)), "ders yükü"),
    ((("tek$", "cift$", "son$"), ("ders",), ("kald", "kalan", "kalirsa")), "tek/çift ders sınav hakkı"),
    ((("takdir", "tesekkur"), ("belge", "ortalama", "almak", "alir")), "onur ve üstün onur öğrencileri"),
    ((("birinci",), ("okul", "bolum", "fakulte", "universite")), "mezuniyet ve dereceye giren öğrenciler"),
    ((("bolum", "program"), ("degistir", "degisik")), "kurum içi yatay geçiş koşulları"),
    ((("baska", "diger", "farkli"), ("bolume", "programa"), ("gecmek", "gecebil", "gecis", "gecer")), "kurum içi yatay geçiş koşulları"),
    ((("universite", "okul"), ("degistir",)), "kurumlar arası yatay geçiş koşulları"),
    ((("baska", "diger", "farkli"), ("universite",), ("gecmek", "gecebil", "gecis", "gecer")), "kurumlar arası yatay geçiş koşulları"),
    ((("baska", "diger", "farkli"), ("universite",), ("okuya", "okumak", "ders")), "özel öğrenci diğer üniversitelerden ders alma"),
    ((("on$",), ("sart", "kosul"), ("ders",)), "ön koşullu dersler"),
    ((("ders",), ("degistir",)), "ders ekleme/silme"),
    ((("yaz$",), ("okul",), ("para", "ucret", "iade")), "yaz okulu ücreti"),
    ((("yaz$",), ("okul",), ("kisi", "acilir", "acilma", "acili")), "öğrenci sayısı yaz okulunda derslerin açılabilmesi"),
    ((("harc",), ("odeme", "yatirma", "gecik")), "öğrenim ücretinin ödenmemesi kayıt yenileme"),
    ((("hazirlik",), ("zorunlu", "okumak", "okuma", "atla", "istege", "var$")), "hazırlık sınıfı zorunlu isteğe bağlı"),
    ((("staj",), ("yaz$",), ("okul",), ("sonra", "bitince", "bittik", "bitimi")), "yaz okulu sonrası staj dönemi"),
    ((("hasta", "rapor"), ("sinav", "vize", "final", "butunleme")), "sınavlar sağlık mazereti mazeret sınavı bütünleme sınavı"),
]


def _matches(words: List[str], groups: Tuple[Tuple[str, ...], ...]) -> bool:
    return all(
        any(word == stem[:-1] if stem.endswith("$") else word.startswith(stem) for word in words for stem in group)
        for group in groups
    )


def regulation_phrases(query: str) -> List[str]:
    """Sorudaki gunluk kaliplarin yonetmelikteki karsiliklari (yoksa bos liste)."""
    words = normalize_text(query).replace("-", " ").replace("/", " ").split()
    words = [word.strip(".,;:!?\"'()") for word in words]
    phrases: List[str] = []
    for groups, phrase in _BRIDGES:
        if phrase not in phrases and _matches(words, groups):
            phrases.append(phrase)
    return phrases


def heading_matches(chunk: dict, phrase: str) -> bool:
    """Parcanin madde basligi ("Madde 26 – Öğrenim süresi ve ek sınavlar") bu sozle basliyor mu?"""
    heading = (chunk.get("baglam") or "").split("–", 1)
    title = normalize_text(heading[1].split(",")[0]).strip() if len(heading) == 2 else ""
    return bool(title) and (title == normalize_text(phrase) or normalize_text(phrase).startswith(title + " "))
