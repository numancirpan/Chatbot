"""Soru niyeti ve kapsam tespiti: program/birim kapsami, konu, takip sorusu ve konuya ozel asks_* dedektorleri."""

import re
from functools import lru_cache
from typing import Dict, List

from core.bolumler import departments, hints as department_hints
from core.etiketler import INTERNATIONAL, document_labels
from core.text import normalize_text, tokenize


DEFAULT_PROGRAM_SCOPE = ""


GENERAL_SCOPE = "genel"


OTHER_SCOPE = "diger_birim"


# Burada yalniz kaynak listesi olmayan bolumler yazar. Listesi olanlar (Makine ve sonrakiler)
# data/bolum_kaynaklari.json'dan gelir (core/bolumler.py); yeni bolum icin bu dosyaya satir eklenmez.
_FIXED_SCOPE_HINTS = {
    "bilgisayar_muhendisligi": [
        "bm.mf.duzce.edu.tr",
        "bilgisayar muhendisligi",
        "bm399",
        "bm499",
    ],
    "orman_muhendisligi": [
        "orman muhendisligi",
    ],
    "orman_endustri_muhendisligi": [
        "orman endustri muhendisligi",
    ],
    "peyzaj_mimarligi": [
        "peyzaj mimarligi",
    ],
    "agac_isleri_endustri_muhendisligi": [
        "agac isleri endustri muhendisligi",
    ],
    "insaat_muhendisligi": [
        "insaat muhendisligi",
        "santiye staji",
        "buro staji",
    ],
    "mimarlik": [
        "mimarlik",
    ],
    "isletme": [
        "isletme",
    ],
    "meslek_yuksekokulu": [
        "meslek yuksekokulu",
        "on lisans",
        "onlisans",
    ],
}


def _scope_hints() -> Dict[str, List[str]]:
    """Butun bolumlerin sozleri. Sira onemli (ilk eslesen kazanir): Bilgisayar, listedeki bolumler, otekiler."""
    fixed = {scope: list(words) for scope, words in _FIXED_SCOPE_HINTS.items()}
    merged = {DEFAULT_LISTED: fixed.pop(DEFAULT_LISTED)}
    for scope, info in departments().items():
        merged[scope] = list(dict.fromkeys([*department_hints(info), *fixed.pop(scope, [])]))
    return {**merged, **fixed}


DEFAULT_LISTED = "bilgisayar_muhendisligi"
PROGRAM_SCOPE_HINTS = _scope_hints()
# Bir bolumun adi baskasinin icinde gecebilir ("Orman Endüstri Mühendisliği" icinde "Endüstri Mühendisliği");
# "İşletmede Mesleki Eğitim" de bir dersin adidir, İşletme bolumu degil. Uzun soz once ayiklanir.
_LONGER_HINTS = {
    hint: [other for words in PROGRAM_SCOPE_HINTS.values() for other in words if hint in other and other != hint]
    for words in PROGRAM_SCOPE_HINTS.values()
    for hint in words
}
_LONGER_HINTS["isletme"] = [*_LONGER_HINTS.get("isletme", []), "isletmede mesleki egitim", "isletmede meslek egitimi"]


def _mentions(text: str, hint: str) -> bool:
    if hint not in text:
        return False
    for longer in _LONGER_HINTS.get(hint, ()):
        text = text.replace(longer, " ")
    return hint in text


# Ders kodunun on eki hangi bolumun dersi oldugunu soyler: BM (Turkce) ve CE (Ingilizce) Bilgisayar'in, MM Makine'nin.
# MAT, FIZ, US gibi ortak kodlar burada yok. Listedeki bolumlerin on ekleri data/bolum_kaynaklari.json'da.
COURSE_CODE_SCOPES = {
    "BM": "bilgisayar_muhendisligi",
    "CE": "bilgisayar_muhendisligi",
    **{prefix: scope for scope, info in departments().items() for prefix in info.get("ders_kodlari", [])},
}
_COURSE_CODE_PATTERN = re.compile(rf"\b({'|'.join(COURSE_CODE_SCOPES)})[ -]?(\d{{3}})\b", re.IGNORECASE)


PROGRAM_SCOPE_LABELS = {
    "bilgisayar_muhendisligi": "Bilgisayar Mühendisliği",
    **{scope: info["ad"] for scope, info in departments().items()},
    "orman_muhendisligi": "Orman Mühendisliği",
    "orman_endustri_muhendisligi": "Orman Endüstri Mühendisliği",
    "peyzaj_mimarligi": "Peyzaj Mimarlığı",
    "agac_isleri_endustri_muhendisligi": "Ağaç İşleri Endüstri Mühendisliği",
    "insaat_muhendisligi": "İnşaat Mühendisliği",
    "mimarlik": "Mimarlık",
    "isletme": "İşletme",
    "meslek_yuksekokulu": "Meslek Yüksekokulu",
}


# Secilen bolumun bagli oldugu fakulte (normalize edilmis tek kelime). Bolum burada yoksa
# aramada fakulte elemesi yapilmaz; emin olunmayan bir eslesme dogru belgeyi saklayabilir.
SCOPE_FACULTIES = {
    "bilgisayar_muhendisligi": "muhendislik",
    **{scope: info["fakulte"] for scope, info in departments().items()},
    "orman_muhendisligi": "orman",
    "orman_endustri_muhendisligi": "orman",
}


OTHER_UNIT_HINTS = [
    "orman muhendisligi",
    "orman endustri muhendisligi",
    "yaban hayati",
    "peyzaj mimarligi",
    "agac isleri endustri muhendisligi",
    "insaat",
    "mimarlik",
    "isletme",
    "teknik egitim fakultesi",
    "meslek yuksekokulu",
    "on lisans",
    "onlisans",
    "santiye",
    "buro staji",
]


TOPIC_HINTS = {
    "staj": ["staj", "sbs", "bm399", "bm499", "staj rapor", "staj defter"],
    "ders_kaydi": ["ders kaydi", "kayit yenile", "ders sec", "obs", "kayitlarini yenilemek"],
    "add_drop": ["add drop", "ekle sil", "ders ekle", "ders birak", "ders sil"],
    "devamsizlik": ["devamsizlik", "devam zorunlulugu", "yoklama"],
    "sinavlar": ["vize", "final", "but", "mazeret", "sinav"],
    "not_sistemi": ["ortalama", "gano", "agno", "not sistemi", "harf notu", "akts"],
    "mezuniyet": ["mezuniyet", "mezun", "diploma", "mezun durumda"],
    "cap_yandal": ["cift anadal", "cap", "yandal"],
    "yatay_gecis": ["yatay gecis", "kurumlararasi gecis", "merkezi yatay gecis"],
    "harc_ucret": ["harc", "katki payi", "ogrenim ucreti", "ucret"],
    "burs": ["burs", "bursu", "bursunu"],
    "askerlik_tecili": ["askerlik", "tecil", "askerlik tecili"],
    "ogrenci_belgesi_transkript": ["ogrenci belgesi", "transkript", "not dokumu"],
    "disiplin": ["disiplin", "uzaklastirma", "kinama"],
    "akademik_takvim_duyurular": ["akademik takvim", "duyuru", "onemli basvuru", "derslerin baslamasi"],
    "yaz_okulu": ["yaz okulu", "yaz okulu kayit", "yaz okulunun"],
    "muafiyet_intibak": ["muafiyet", "intibak", "esdegerlik", "ders saydirma"],
}


TOPIC_LABELS = {
    "staj": "Staj",
    "ders_kaydi": "Ders Kaydi / Kayit Yenileme",
    "add_drop": "Add-Drop",
    "devamsizlik": "Devamsizlik",
    "sinavlar": "Sinavlar",
    "not_sistemi": "Not Sistemi / Ortalama",
    "mezuniyet": "Mezuniyet",
    "cap_yandal": "CAP / Yandal",
    "yatay_gecis": "Yatay Gecis",
    "harc_ucret": "Harc / Ucret",
    "burs": "Burs",
    "ogrenci_belgesi_transkript": "Ogrenci Belgesi / Transkript",
    "askerlik_tecili": "Askerlik Tecili",
    "disiplin": "Disiplin Islemleri",
    "akademik_takvim_duyurular": "Akademik Takvim / Duyurular",
    "yaz_okulu": "Yaz Okulu",
    "muafiyet_intibak": "Muafiyet / Intibak",
}


def asks_staj_timing(query: str) -> bool:
    normalized = normalize_text(query)
    return "staj" in normalized and any(
        marker in normalized
        for marker in ["hangi donem", "hangi donemlerde", "hangi yariyil", "ne zaman yap", "ne zaman yapmam"]
    )


def asks_staj_course_registration(query: str) -> bool:
    normalized = normalize_text(query)
    return "staj" in normalized and any(
        marker in normalized for marker in ["saydir", "saydirabilir", "saydirabilir miyim", "unut", "unuttum", "staj 1", "staj1", "obs", "takip eden yariyil"]
    )


def asks_staj_missed_period(query: str) -> bool:
    normalized = normalize_text(query)
    return "staj" in normalized and any(
        marker in normalized
        for marker in ["yapamazsam", "yapamazsa", "yapamaz isem", "doneminde", "ertelersem", "yapamazsak", "ne olur"]
    )


def asks_staj_duration(query: str) -> bool:
    normalized = normalize_text(query)
    if "staj" not in normalized:
        return False
    return any(
        re.search(pattern, normalized)
        for pattern in [
            r"\bkac gun\b",
            r"\bkac is gunu\b",
            r"\bsure\b",
            r"\bsuresi\b",
            r"\bne kadar\b",
        ]
    )


def asks_staj_count(query: str) -> bool:
    normalized = normalize_text(query)
    if "staj" not in normalized:
        return False
    count_markers = [
        "kac kere",
        "kac staj",
        "kac tane staj",
        "kac zorunlu staj",
        "kac kez",
        "staj sayisi",
        "staj yapmaliyim",
        "staj yapmali",
        "staj i",
        "staj ii",
        "bm399",
        "bm499",
    ]
    return any(marker in normalized for marker in count_markers)


def asks_staj_report_submission(query: str) -> bool:
    normalized = normalize_text(query)
    if "staj" not in normalized:
        return False
    report_markers = [
        "rapor",
        "defter",
        "dosya",
        "sbs",
        "teslim",
        "yukle",
        "degerlendiril",
    ]
    process_markers = [
        "zamaninda",
        "gec",
        "surec",
        "nasil",
        "ne olur",
        "ne zaman",
        "teslim etmeyen",
        "teslim etmez",
        "yuklemez",
        "yuklemedim",
    ]
    return any(marker in normalized for marker in report_markers) and any(
        marker in normalized for marker in process_markers
    )


def asks_staj_application(query: str) -> bool:
    normalized = normalize_text(query)
    return "staj" in normalized and any(
        marker in normalized for marker in ["basvuru", "basvurusu", "basvur", "nasil yapilir", "nasil oluyor"]
    )


def asks_staj_documents(query: str) -> bool:
    normalized = normalize_text(query)
    return "staj" in normalized and any(
        marker in normalized for marker in ["belge", "belgeler", "evrak", "form", "dokuman"]
    )


def asks_disciplinary_scholarship_loss(query: str) -> bool:
    normalized = normalize_text(query)
    return "burs" in normalized and any(marker in normalized for marker in ["disiplin", "ceza", "uzaklastirma"])


def asks_makeup_exam_with_missing_internship(query: str) -> bool:
    normalized = normalize_text(query)
    exam_markers = [
        "tek cift",
        "tek ders",
        "cift ders",
        "tek cift sinav",
        "tek cift ders sinav",
    ]
    internship_markers = [
        "staj",
        "yz",
        "yetersiz",
        "kalan",
        "tek dersim",
        "bir dersim",
        "kayitlanmamis",
        "kayitlanmadi",
        "kayitlanmadiysam",
        "yapmamis",
        "yapamamis",
    ]
    return any(marker in normalized for marker in exam_markers) and any(
        marker in normalized for marker in internship_markers
    )


def asks_yaz_okulu_attendance(query: str) -> bool:
    normalized = normalize_text(query)
    return "yaz okulu" in normalized and any(
        marker in normalized for marker in ["devam", "devamsizlik", "devam zorunlulugu", "yoklama"]
    )


def asks_yaz_okulu_equivalence_approval(query: str) -> bool:
    normalized = normalize_text(query)
    return "yaz okulu" in normalized and any(marker in normalized for marker in ["esdeger", "sayilmasi", "saydir"]) and any(
        marker in normalized for marker in ["onay", "kimin", "kimden", "sart"]
    )


def asks_staj_insurance(query: str) -> bool:
    normalized = normalize_text(query)
    return "staj" in normalized and "sigorta" in normalized


def asks_graduation_with_incomplete_internship(query: str) -> bool:
    normalized = normalize_text(query)
    graduation_markers = ["mezun", "mezuniyet", "diploma"]
    internship_markers = ["staj", "stajini", "stajim", "staj eksik", "staj eksikse", "stajini tamamlamamis"]
    incomplete_markers = ["eksik", "tamamlamamis", "tamamlanmamis", "yapmamis", "kalmis", "almadan", "bitirmeden"]
    return (
        any(marker in normalized for marker in graduation_markers)
        and any(marker in normalized for marker in internship_markers)
        and any(marker in normalized for marker in incomplete_markers)
    )


def asks_graduation_requirements(query: str) -> bool:
    normalized = normalize_text(query)
    if not any(marker in normalized for marker in ["mezun", "mezuniyet", "diploma"]):
        return False
    return any(
        marker in normalized
        for marker in ["sart", "sartlar", "kosul", "kosullar", "gerek", "gerekiyor", "temel", "yeterli"]
    )


def asks_graduation_ranking(query: str) -> bool:
    normalized = normalize_text(query)
    return "mezuniyet" in normalized and any(marker in normalized for marker in ["basari siralamasi", "siralamasi", "siralama"])


def asks_temporary_graduation_document(query: str) -> bool:
    normalized = normalize_text(query)
    return any(marker in normalized for marker in ["gecici mezuniyet belgesi", "mezuniyet belgesi"]) and any(
        marker in normalized for marker in ["ne zaman", "verilir", "alabilirim", "cikar"]
    )


def asks_post_upload_graduation(query: str) -> bool:
    normalized = normalize_text(query)
    if "staj" not in normalized and "rapor" not in normalized:
        return False
    if "mezun" not in normalized:
        return False
    return any(
        marker in normalized
        for marker in ["yukledikten sonra", "yukledim", "raporu yukle", "mail", "e posta", "degerlendirme talebi"]
    )


def asks_butunleme_grade_effect(query: str) -> bool:
    normalized = normalize_text(query)
    return "but" in normalized and "not" in normalized and any(marker in normalized for marker in ["ortalama", "etkiler", "gano", "agno"])


def asks_gano_calculation(query: str) -> bool:
    normalized = normalize_text(query)
    return any(marker in normalized for marker in ["gano", "agno", "agirlikli genel not"]) and any(
        marker in normalized for marker in ["nasil", "hesap", "nedir"]
    )


def asks_course_success_grade(query: str) -> bool:
    normalized = normalize_text(query)
    return any(marker in normalized for marker in ["basari notu", "ders basari notu", "ders notu"]) and any(
        marker in normalized for marker in ["nasil", "hesap", "belirlen"]
    )


def asks_required_final_grade(query: str) -> bool:
    normalized = normalize_text(query)
    return "final" in normalized and any(marker in normalized for marker in ["kac almam", "kac almak", "gecmem"])


def asks_student_document(query: str) -> bool:
    normalized = normalize_text(query)
    return "ogrenci belgesi" in normalized


def asks_transcript_document(query: str) -> bool:
    normalized = normalize_text(query)
    return "transkript" in normalized or "not dokumu" in normalized or "not cizelgesi" in normalized


def asks_document_or_student_affairs_contact(query: str) -> bool:
    normalized = normalize_text(query)
    if "ogrenci isleri" in normalized and any(marker in normalized for marker in ["iletisim", "nasil ulas", "e posta", "mail"]):
        return True
    if "e devlet" in normalized and any(marker in normalized for marker in ["alamazsam", "alamadigim", "temin edemezsem"]):
        return True
    return "belge" in normalized and any(
        marker in normalized
        for marker in [
            "nereye basvur",
            "hangi birime",
            "e posta",
            "mail",
            "alamadigim",
            "alamazsam",
            "islak imzali",
        ]
    )


def asks_discipline_regulation_access(query: str) -> bool:
    normalized = normalize_text(query)
    return "disiplin" in normalized and any(marker in normalized for marker in ["mevzuat", "nereden", "ulas", "bul"])


def asks_cap_gpa_requirement(query: str) -> bool:
    normalized = normalize_text(query)
    return any(marker in normalized for marker in ["cap", "cift anadal"]) and any(
        marker in normalized for marker in ["ortalama", "agno", "gano", "sart"]
    )


def asks_transfer_dates(query: str) -> bool:
    normalized = normalize_text(query)
    return "yatay gecis" in normalized and any(
        marker in normalized
        for marker in ["ne zaman", "tarih", "basvuru", "takvim", "ilan", "duyuru", "nereden takip"]
    )


def asks_registration_date_or_process(query: str) -> bool:
    normalized = normalize_text(query)
    return any(
        marker in normalized
        for marker in [
            "ders kaydi",
            "kayit yenileme",
            "add drop",
            "add-drop",
            "ekle sil",
            "ekle-sil",
            "ders ekle",
            "ders birak",
            "dersi birak",
            "danisman onayi",
            "danisman onay",
            "obs",
        ]
    )


def asks_max_akts(query: str) -> bool:
    normalized = normalize_text(query)
    return "akts" in normalized and any(marker in normalized for marker in ["en fazla", "maksimum", "kac", "daha fazla"])


def asks_upper_course_with_failed_course(query: str) -> bool:
    normalized = normalize_text(query)
    return any(marker in normalized for marker in ["ustten ders", "ustten", "ust siniftan"]) and any(
        marker in normalized for marker in ["alttan", "kalan ders", "dersim varsa"]
    )


def asks_final_exam_dates(query: str) -> bool:
    normalized = normalize_text(query)
    return "final" in normalized and any(marker in normalized for marker in ["tarih", "ne zaman", "nereden"])


def asks_exam_schedule_location(query: str) -> bool:
    normalized = normalize_text(query)
    return "sinav program" in normalized and any(marker in normalized for marker in ["nerede", "nereden", "yayin"])


def asks_single_course_exam(query: str) -> bool:
    normalized = normalize_text(query)
    return any(marker in normalized for marker in ["tek ders", "cift ders", "tek cift", "tek/cift"]) and "sinav" in normalized


def asks_military_deferral(query: str) -> bool:
    normalized = normalize_text(query)
    return "askerlik" in normalized and any(marker in normalized for marker in ["tecil", "ertele", "ne yap"])


def is_program_specific_query(query: str) -> bool:
    normalized = normalize_text(query)
    if infer_query_scope(query):
        return True
    program_specific_markers = [
        "staj",
        "bm399",
        "bm499",
        "staj1",
        "staj 1",
        "staj2",
        "staj 2",
    ]
    return any(marker in normalized for marker in program_specific_markers)


# Staj sorulari cogu zaman bolume gore degisir (sure, donem, defter). Bunlar degismez: staj
# sigortasini (SGK) universite yapar ve stajin mezuniyet sarti olmasi Lisans Yonetmeligi'nde.
# Boyle sorularda bolum sorulmaz; cevap genel belgelerden yazilir (K2 24 Ara: staj_004, mezuniyet_005).
UNIVERSITY_WIDE_STAJ_MARKERS = ["sigorta", "sgk", "mezun", "diploma"]


def asks_university_wide_staj_rule(query: str) -> bool:
    """Staj sorusu ama cevabi tum bolumlerde ayni mi (sigorta, mezuniyet sarti)?"""
    normalized = normalize_text(query)
    return not infer_query_scope(query) and any(marker in normalized for marker in UNIVERSITY_WIDE_STAJ_MARKERS)


def infer_chunk_scope(chunk: Dict) -> str:
    normalized_content = normalize_text(chunk.get("content", ""))
    normalized_url = chunk.get("source_url", "").lower()

    for scope_name, hints in PROGRAM_SCOPE_HINTS.items():
        if any(_mentions(normalized_content, hint) or hint in normalized_url for hint in hints):
            return scope_name

    if any(hint in normalized_content or hint in normalized_url for hint in OTHER_UNIT_HINTS):
        return OTHER_SCOPE

    return GENERAL_SCOPE


_TITLE_UNIT_PATTERN = re.compile(r"((?:\w+ ){1,2})(?:fakultesi|yuksekokulu)\b")
_TITLE_UNIT_FILLERS = {"u", "ve", "universitesi", "yili", "formu", "defteri", "meslek"}
# Hazirlik sinifi her bolumu ilgilendirir: Yabanci Diller Yuksekokulu baska birim sayilmaz.
_SHARED_UNITS = {"diller"}


def belongs_to_other_faculty(chunk: Dict, scope: str, query: str = "") -> bool:
    """Belgenin BASLIGI, secilen bolumun fakultesi disinda bir birimi mi adlandiriyor?

    "Orman Fakultesi Staj Yonergesi" Bilgisayar Muhendisligi ogrencisi icin baska birimin
    belgesidir. Yalniz basliga bakilir: metinde baska birimin adi gecmesi belgeyi disarida birakmaz.
    Soru o birimi kendisi aniyorsa ("Tip Fakultesine yatay gecis") belge kalir.
    """
    own = SCOPE_FACULTIES.get(scope)
    if not own:
        return False
    match = _TITLE_UNIT_PATTERN.search(normalize_text(chunk.get("source_title", "")))
    if not match:
        return False
    words = set(match.group(1).split()) - _TITLE_UNIT_FILLERS
    if not words or own in words or words & _SHARED_UNITS:
        return False
    return not words & set(normalize_text(query).split())


@lru_cache(maxsize=64)
def _course_code_units(query: str) -> frozenset:
    """Sorudaki ders kodlarinin bolumleri. hidden_for_scope ayni soruyu binlerce parca icin sorar; bir kez aranir."""
    return frozenset(course_codes(query).values())


def hidden_for_scope(chunk: Dict, scope: str, query: str = "") -> bool:
    """Belge, secilen bolumun ogrencisini ilgilendirmeyen bir birime mi ait? Oyleyse aramaya girmez.

    Yalniz ETIKETE bakar (data/belge_etiketleri.json): ogrenci kendi bolumunun, fakultesinin ve
    universitenin belgelerini gorur. Etiketi olmayan belge hicbir zaman saklanmaz; basligi baska fakulteyi
    adlandiriyorsa yalniz geri plana alinir (bkz. belongs_to_other_faculty). Soru o birimi aniyorsa belge kalir.
    Bolum secilmemisse kaynak listesindeki bolumlerin belgeleri, soru o bolumu ya da ders kodunu anmiyorsa saklanir.
    """
    label = chunk.get("etiket")
    if label is None:
        return False
    labels = document_labels()
    if not scope:
        return labels.only_when_chosen(label) and not labels.named_in(label, query) and not label.units & _course_code_units(query)
    return not labels.applies_to_unit(label, scope) and not labels.named_in(label, query)


def names_unnamed_unit(chunk: Dict, query: str) -> bool:
    """Belgenin basligi soruda adi gecmeyen bir fakulteyi/yuksekokulu adlandiriyor mu?

    Bolum secilmemisken genel bir soruda ("Saglik raporu devamsizligi siler mi?") "Orman Fakultesi
    Staj Uygulama Yonergesi" gibi tek bir birimin belgesi ilk siraya cikip cevap o birimin kurali
    olarak yaziliyordu (K2 25 Ara, devamsizlik_006). Hazirlik (Yabanci Diller) ortak sayilir.
    Etikete bilerek baglanmadi: bolum secilmemisken bir bolumun sayfasini geri almak dogru olabilir de olmayabilir
    de; denemede K1 (BM25) %69,1'den %64,9'a dustu (26 Ara). Bolum secili arama etiketi kullanir (hidden_for_scope).
    """
    match = _TITLE_UNIT_PATTERN.search(normalize_text(chunk.get("source_title", "")))
    if not match:
        return False
    words = set(match.group(1).split()) - _TITLE_UNIT_FILLERS
    if not words or words & _SHARED_UNITS:
        return False
    return not words & set(normalize_text(query).split())


# Lisans disindaki egitim duzeyleri. Basliginda bunlardan biri olan belge (or. "Ön Lisans Eğitim Öğretim ve
# Sınav Yönetmeliği") lisans yonetmeligiyle neredeyse ayni maddeleri tasidigi icin aramada one cikip lisans
# ogrencisine yanlis duzeyin kurali olarak yaziliyordu (K2 25 Ara: devamsizlik, akademik takvim).
_OTHER_LEVEL_TITLE = ("on lisans", "onlisans", "lisansustu", "yuksek lisans", "doktora")
# Lisans ogrencisine ait olsa da ayri bir program; soru adini anmadikca geri plana alinir.
_SEPARATE_PROGRAM_TITLE = ("pedagojik formasyon",)
_LEVEL_QUERY_WORDS = (
    "on lisans", "onlisans", "lisansustu", "yuksek lisans", "doktora", "master", "tezli", "tezsiz",
    "formasyon", "meslek yuksekokulu", "myo",
)


def _has_plain_lisans(normalized_title: str) -> bool:
    """Baslikta tek basina "lisans" var mi? ("önlisans/lisans" evet, "ön lisans" ve "lisansüstü" hayir)."""
    words = normalized_title.split()
    return any(word == "lisans" and (i == 0 or words[i - 1] != "on") for i, word in enumerate(words))


# Yalniz yabanci uyruklu / uluslararasi ogrencilere ait belge (etiketinde hedef "uluslararasi"): soru
# bunlari anmiyorsa geri plana alinir. "Burs başvurusu nasıl yapılır?" sorusu yalniz yabanci uyruklulara
# acik Türkiye Bursları ile cevaplaniyordu (K2 #11, 27 Ara: 3 burs cevabi). "yabanci dil" bu kelimelerden
# biri degil: yalniz "yabanci" yetmez.
_INTERNATIONAL_QUERY_WORDS = (
    "uluslararasi", "yabanci uyruk", "yabanci ogrenci", "yos", "turkiye burslari", "ikamet izni",
    "international", "foreign student", "foreign national",
)


def names_international(query: str) -> bool:
    """Soru yabanci uyruklu / uluslararasi ogrenciyi aniyor mu?"""
    padded = f" {normalize_text(query)}"
    return any(f" {word}" in padded for word in _INTERNATIONAL_QUERY_WORDS)


def names_group(words, query: str) -> bool:
    """Soru belgenin ozel grubunu (etiket "yalniz_anilinca") aniyor mu? Kelime listesi bossa belge herkes icindir.

    27-28 Aralik olcumlerinde K2 yanlislarinin cogu, soranin degil baska bir grubun kuralini veriyordu:
    "Bütünleme sınavı var mı?" sorusuna hazirlik sinifi yonergesinin kosulu, "Final tarihleri nereden
    öğrenilir?" sorusuna azami sure sonu ek sure ogrencilerinin takvimi, "Transkript nereden alınır?" sorusuna
    sosyal transkript. Belge elenmez, yalniz puani dusurulur: baska kaynak yoksa yine gelir.
    """
    if not words:
        return True
    padded = f" {normalize_text(query)}"
    return any(f" {word}" in padded for word in words)


def names_other_level(chunk: Dict, query: str) -> bool:
    """Belgenin basligi lisans disinda bir duzeyi (ön lisans, lisansüstü) ya da ayri bir programi
    (pedagojik formasyon) adlandiriyor ve soru o duzeyi anmiyor mu?

    Iki duzeyi birlikte kapsayan belgeler ("Önlisans/Lisans Yatay Geçiş Yönetmeliği") sayilmaz.
    Belge elenmez, yalniz puani dusurulur: baska kaynak yoksa yine gelir.
    Yalniz yabanci uyruklu ogrencilere ait belge de (etiket hedefi "uluslararasi") soru bunu anmiyorsa
    ayni sekilde geri plana alinir (bkz. names_international). Ozel bir grubun belgesi de (etiket
    "yalniz_anilinca") soru o grubu anmiyorsa geri plana alinir (bkz. names_group).
    Etiketli belgede duzey basliktan degil etiketten gelir ("Yeterlilik Sınavı" lisansustudur, "Ön Lisans
    Diploması Talep Formu"nu lisans ogrencisi doldurur; basliklari ikisini de soylemez).
    """
    label = chunk.get("etiket")
    if label is not None and getattr(label, "audience", "") == INTERNATIONAL and not names_international(query):
        return True
    if label is not None and not names_group(getattr(label, "named_only", ()), query):
        return True
    title = normalize_text(chunk.get("source_title", ""))
    if label is None and not title:
        return False
    padded_query = f" {normalize_text(query)} "
    if any(f" {word} " in padded_query or f" {word}" in padded_query for word in _LEVEL_QUERY_WORDS):
        return False
    if label is not None:
        return "lisans" not in label.levels or label.topic == "formasyon"
    if any(marker in title for marker in _SEPARATE_PROGRAM_TITLE):
        return True
    return any(marker in title for marker in _OTHER_LEVEL_TITLE) and not _has_plain_lisans(title)


def infer_query_scope(query: str) -> str:
    normalized = normalize_text(query)
    for scope_name, hints in PROGRAM_SCOPE_HINTS.items():
        if any(_mentions(normalized, hint) for hint in hints):
            return scope_name
    return ""


def course_codes(query: str) -> Dict[str, str]:
    """Sorudaki bolume ozgu ders kodlari ve bolumleri: "mm 232 kaç AKTS" -> {"MM232": "makine_muhendisligi"}."""
    return {
        f"{prefix.upper()}{number}": COURSE_CODE_SCOPES[prefix.upper()]
        for prefix, number in _COURSE_CODE_PATTERN.findall(query)
    }


def infer_course_code_scope(query: str) -> str:
    """Sorudaki ders kodlari tek bir bolume aitse o bolum; kod yoksa ya da iki bolumun kodu varsa bos."""
    scopes = set(course_codes(query).values())
    return scopes.pop() if len(scopes) == 1 else ""


def infer_topic(chunk: Dict) -> str:
    normalized_content = normalize_text(chunk.get("content", ""))
    normalized_url = chunk.get("source_url", "").lower()
    kategori = normalize_text(chunk.get("kategori", ""))
    source_title = normalize_text(chunk.get("source_title", ""))
    haystack = f"{normalized_content} {normalized_url} {kategori} {source_title}"

    if "bm.mf.duzce.edu.tr/sayfa/878b" in normalized_url:
        return "staj"
    if "bm.mf.duzce.edu.tr/sayfa/17ac" in normalized_url:
        return "yaz_okulu"
    if "mf.duzce.edu.tr/sayfa/967a" in normalized_url:
        return "staj"

    specific_categories = {
        "staj",
        "yaz_okulu",
        "cap_yandal",
        "yatay_gecis",
        "muafiyet_intibak",
        "mezuniyet",
        "harc_ucret",
        "disiplin",
        "burs",
        "askerlik_tecili",
        "ders_kaydi",
        "add_drop",
        "devamsizlik",
        "sinavlar",
        "not_sistemi",
        "ogrenci_belgesi_transkript",
    }
    if kategori in specific_categories:
        return kategori

    priority_topics = [
        "cap_yandal",
        "yatay_gecis",
        "muafiyet_intibak",
        "yaz_okulu",
        "staj",
        "harc_ucret",
        "burs",
        "askerlik_tecili",
        "disiplin",
        "ogrenci_belgesi_transkript",
        "ders_kaydi",
        "add_drop",
        "devamsizlik",
        "sinavlar",
        "not_sistemi",
        "mezuniyet",
        "akademik_takvim_duyurular",
    ]

    for topic in priority_topics:
        hints = TOPIC_HINTS.get(topic, [])
        if any(hint in haystack for hint in hints):
            if topic == "cap_yandal" and any(marker in haystack for marker in ["mezuniyet", "diploma", "gecici mezuniyet"]):
                continue
            return topic

    if kategori:
        return kategori
    return "genel"


def infer_query_topic(query: str) -> str:
    normalized = normalize_text(query)

    if asks_post_upload_graduation(query):
        return "staj"
    if (
        asks_graduation_with_incomplete_internship(query)
        or asks_graduation_requirements(query)
        or asks_graduation_ranking(query)
        or asks_temporary_graduation_document(query)
    ):
        return "mezuniyet"
    if asks_yaz_okulu_attendance(query) or asks_yaz_okulu_equivalence_approval(query) or "yaz okulu" in normalized:
        return "yaz_okulu"
    if asks_makeup_exam_with_missing_internship(query):
        return "sinavlar"
    if asks_registration_date_or_process(query) or asks_max_akts(query) or asks_upper_course_with_failed_course(query):
        if any(marker in normalized for marker in ["add drop", "add-drop", "ders ekle", "ders birak", "dersi birak"]):
            return "add_drop"
        return "ders_kaydi"
    if asks_student_document(query) or asks_transcript_document(query) or asks_document_or_student_affairs_contact(query):
        return "ogrenci_belgesi_transkript"
    if asks_military_deferral(query):
        return "askerlik_tecili"
    if asks_gano_calculation(query) or asks_butunleme_grade_effect(query) or asks_course_success_grade(query) or asks_required_final_grade(query):
        return "not_sistemi"
    if asks_discipline_regulation_access(query) or asks_disciplinary_scholarship_loss(query):
        return "disiplin"
    if asks_cap_gpa_requirement(query):
        return "cap_yandal"
    if asks_transfer_dates(query):
        return "yatay_gecis"
    if (
        asks_staj_timing(query)
        or asks_staj_course_registration(query)
        or asks_staj_missed_period(query)
        or asks_staj_duration(query)
        or asks_staj_count(query)
        or asks_staj_report_submission(query)
        or asks_staj_application(query)
        or asks_staj_documents(query)
        or asks_staj_insurance(query)
        or "staj" in normalized
    ):
        return "staj"
    if "devamsiz" in normalized or "devam zorunlulugu" in normalized or "yoklama" in normalized:
        return "devamsizlik"
    if asks_exam_schedule_location(query) or asks_final_exam_dates(query) or asks_single_course_exam(query) or "sinav" in normalized or "butunleme" in normalized or "mazeret" in normalized:
        return "sinavlar"
    if "muafiyet" in normalized or "intibak" in normalized:
        return "muafiyet_intibak"
    if "harc" in normalized or "ucret" in normalized or "katki payi" in normalized:
        return "harc_ucret"
    if "burs" in normalized:
        return "burs"
    if "yatay gecis" in normalized:
        return "yatay_gecis"
    if "cap" in normalized or "cift anadal" in normalized or "yandal" in normalized:
        return "cap_yandal"

    return infer_topic({"content": query, "source_url": "", "kategori": ""})


def is_scope_clarification_query(query: str) -> bool:
    normalized = normalize_text(query)
    if not infer_query_scope(query):
        return False
    if len(tokenize(query)) > 8:
        return False
    topic_markers = [
        "staj",
        "yaz okulu",
        "ders",
        "sinav",
        "harc",
        "akts",
        "belge",
        "basvuru",
        "kac",
        "ne zaman",
        "hangi",
        "nasil",
        "nedir",
        "olur mu",
        "girebilir",
    ]
    return not any(marker in normalized for marker in topic_markers)


def is_elliptical_query(query: str) -> bool:
    """Kendi basina konusu olmayan kisa soru: "spesifik gün istiyorum", "daha net söyler misin".

    Konu (staj, yaz okulu...) ve bolum gecmeyen, en fazla 6 kelimelik soru; sohbet gecmisi varsa
    bir onceki sorunun devami sayilir. Selamlasma ve tesekkur bunlardan once ayri cevaplanir.
    """
    if len(tokenize(query)) > 6:
        return False
    return infer_query_topic(query) == "genel" and not infer_query_scope(query)


def is_follow_up_query(query: str, in_chat: bool = False) -> bool:
    """Soru bir takip kalibiyla mi basliyor ("peki", "bu staj", "ya ...")?

    in_chat: sohbette onceki mesaj var. O zaman "ya" yalniz kelime olarak sayilir; yoksa "yaz okulu",
    "yatay geçiş" ve "yandal" ile baslayan her yeni soru onceki sorunun devami saniliyor ve arama ona
    ekleniyordu. Ilk soruda eklenecek onceki soru olmadigi icin orada davranis degismez.
    """
    normalized = normalize_text(query)
    follow_up_markers = [
        "peki",
        "tamam",
        "o zaman",
        "bu durumda",
        "buna gore",
        "bunun icin",
        "bunlar",
        "bunlardan",
        "bu ders",
        "bu staj",
        "bu belge",
        "o ders",
        "o staj",
        "o belge",
        "ya",
    ]
    if any(normalized.startswith(marker) for marker in follow_up_markers if not (in_chat and marker == "ya")):
        return True
    if in_chat and normalized.split(" ")[0] in {"ya", "yani"}:
        return True
    # "Yatay geçiş başvurusu nasıl yapılır?" kendi konusunu soyler; "nasıl yapılır?" onceki konuyu surdurur.
    if in_chat and infer_query_topic(query) != "genel":
        return False
    if len(tokenize(query)) <= 5 and any(
        marker in normalized
        for marker in ["kac kere", "hangi donemde", "ne zaman", "nasil", "belgeler", "evraklar", "neler"]
    ):
        return True
    return False


# Ogrencilerin kullandigi ama belgelerde gecmeyen terimler: aramaya belgedeki karsiligi eklenir.
# Akademik takvimde "add-drop" yok, "Ders Ekleme / Silme" var.
# "ÇAP" kisaltmasi akademik takvimde gecmiyor; orada "Çift Anadal ve Yandal Başvuruları" yaziyor (K2 25 Ara).
# "GANO" yonetmelikte gecmiyor; ayni ortalama orada "AGNO" (ağırlıklı genel not ortalaması) (K2 26 Ara).
SEARCH_TERM_EXPANSIONS = {
    "add drop": "ders ekleme silme",
    "cap": "çift anadal",
    "gano": "agno ağırlıklı genel not ortalaması",
}

# Kelime koku eslesmesi: ogrenci "bırakmak, bırakırsam, vazgeçtim" yazar, yonergeler ayni islemi
# "kayıt silme" ve "ilişiğin kesilmesi" diye adlandirir (Yandal Program Yönergesi Madde 10; K2 26 Ara,
# "Yandalı bırakmak istersem ne olur?" sorusunda bu madde aramaya hic gelmiyordu).
# "Final" akademik takvimde gecmiyor; orada "Dönem Sonu Sınavları", yonetmeliklerde "yarıyıl sonu sınavı" yaziyor
# ("Final tarihleri nereden öğrenilir?" sorusunda takvimin sinav satiri kanita gelmedi; K2 #10, 27 Ara).
SEARCH_STEM_EXPANSIONS = {
    "final": "dönem sonu sınavları",
    "birak": "kayıt silme ilişiğin kesilmesi",
    "vazgec": "kayıt silme ilişiğin kesilmesi",
}

# Iki kokun birlikte gectigi sorular: ogrenci "mezuniyet şartları", "mezun olmak için ne gerekir" der;
# yonetmelik ayni kurali "Mezun olmaya hak kazanmak için ..." diye yazar (Lisans Yönetmeliği Madde 36).
# Yalniz sart/gereklilik soran sorularda eklenir: "mezuniyet belgesi", "mezuniyet başvurusu" sorularini
# mezuniyet sartlari maddesine cekmesin.
SEARCH_PAIR_EXPANSIONS = [
    (("mezun",), ("sart", "kosul", "gerek", "olabil", "olmak"), "mezun olmaya hak kazanmak"),
]

# Ogrenci bir belgeyi "nereden alırım / nasıl alınır" diye sorar; belgeyi anlatan duyurular ayni isi
# "e-Devlet Kapısı üzerinden temin ediniz", "Öğrenci İşleri Bürosundan temin edebilirsiniz" diye yazar
# (28-29 Ara olcumleri: "Transkript nereden alınır?" sorusunda bu duyuru BM25'te 94. siradaydi, bot
# "bilgi bulunamadı" dedi; kanitlara transkriptin gectigi staj ve muafiyet sayfalari doldu).
# Mezuniyet belgesi ve diploma eklenmez: onlari Diploma Yönergesi anlatir, e-Devlet duyurusu degil.
DOCUMENT_REQUEST_SEARCH = "e-devlet kapısı üzerinden temin belge talebi öğrenci işleri bürosu"
_DOCUMENT_STEMS = ("transkript", "belge", "dokum", "karne")
_DOCUMENT_ASK_STEMS = ("nereden", "nerden", "nasil", "alin", "alabil", "alir", "temin", "cikar", "edin")
_DOCUMENT_OTHER_RULES = ("mezun", "diploma")


def _asks_for_document(words: list) -> bool:
    def has(stems):
        return any(word.startswith(stem) for word in words for stem in stems)

    return has(_DOCUMENT_STEMS) and has(_DOCUMENT_ASK_STEMS) and not has(_DOCUMENT_OTHER_RULES)


def expand_search_terms(query: str) -> str:
    """Sorudaki terimin belgedeki karsiligini aramaya ekler. Terim kelime olarak eslesir ("cap" "kacap"ta degil),
    kok ise kelimenin basinda ("birak" "bırakırsam"da)."""
    normalized = normalize_text(query).replace("-", " ")
    padded = f" {normalized} "
    words = normalized.split()
    extra = [value for key, value in SEARCH_TERM_EXPANSIONS.items() if f" {key} " in padded]
    for stem, value in SEARCH_STEM_EXPANSIONS.items():
        if value not in extra and any(word.startswith(stem) for word in words):
            extra.append(value)
    for first_stems, second_stems, value in SEARCH_PAIR_EXPANSIONS:
        if value in extra:
            continue
        if any(word.startswith(stem) for word in words for stem in first_stems) and any(
            word.startswith(stem) for word in words for stem in second_stems
        ):
            extra.append(value)
    if _asks_for_document(words):
        extra.append(DOCUMENT_REQUEST_SEARCH)
    return " ".join([query, *extra]) if extra else query


# "staj dışında", "staj hariç": soru o konuyu ISTEMIYOR, ama kelime aramada en guclu terim olup o konunun
# belgelerini getiriyordu ("staj dışında hangi mezuniyet şartları" sorusunda 20 parcanin coğu staj
# sayfasiydi, Lisans Yönetmeliği'nin mezuniyet maddesi gelmedi; K2 26 Ara). Disarida birakilan kelime
# aramadan cikarilir. Yer bildiren kaliplar ("yurt dışında", "mesai dışında") anlamli oldugu icin kalir.
_EXCLUSION_WORDS = {"disinda", "disindaki", "haric", "haricinde", "harici", "haricindeki"}
_PLACE_BEFORE_EXCLUSION = {"yurt", "yurtici", "mesai", "kampus", "universite", "okul", "il", "sehir", "ulke"}


def drop_excluded_terms(query: str) -> str:
    """Sorudan "X dışında / X hariç" kalibindaki X'i ve kalip kelimesini cikarir (yalniz arama icin)."""
    words = str(query or "").split()
    normalized = [normalize_text(word).strip(".,;:!?\"'()") for word in words]
    drop = set()
    for i, word in enumerate(normalized):
        if word in _EXCLUSION_WORDS and i > 0 and normalized[i - 1] not in _PLACE_BEFORE_EXCLUSION:
            drop.update({i - 1, i})
    if not drop:
        return query
    kept = [word for i, word in enumerate(words) if i not in drop]
    return " ".join(kept) if kept else query
