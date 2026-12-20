"""Soru niyeti ve kapsam tespiti: program/birim kapsami, konu, takip sorusu ve konuya ozel asks_* dedektorleri."""

import re
from typing import Dict, List

from core.text import normalize_text, tokenize


DEFAULT_PROGRAM_SCOPE = ""


GENERAL_SCOPE = "genel"


OTHER_SCOPE = "diger_birim"


PROGRAM_SCOPE_HINTS = {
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


PROGRAM_SCOPE_LABELS = {
    "bilgisayar_muhendisligi": "Bilgisayar Mühendisliği",
    "orman_muhendisligi": "Orman Mühendisliği",
    "orman_endustri_muhendisligi": "Orman Endüstri Mühendisliği",
    "peyzaj_mimarligi": "Peyzaj Mimarlığı",
    "agac_isleri_endustri_muhendisligi": "Ağaç İşleri Endüstri Mühendisliği",
    "insaat_muhendisligi": "İnşaat Mühendisliği",
    "mimarlik": "Mimarlık",
    "isletme": "İşletme",
    "meslek_yuksekokulu": "Meslek Yüksekokulu",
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


def asks_external_summer_school_course(query: str) -> bool:
    normalized = normalize_text(query)
    if "yaz okulu" not in normalized:
        return False
    if re.search(r"\b\w*niversit\w*\b", normalized):
        return True
    return any(
        marker in normalized
        for marker in [
            "baska universite",
            "baska universit",
            "diger universite",
            "universiteden",
            "niversiteden",
            "universitelerden",
            "universitemiz disinda",
            "misafir ogrenci",
            "disaridan ders",
        ]
    )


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


def asks_practical_course_attendance(query: str) -> bool:
    normalized = normalize_text(query)
    return "uygulamali ders" in normalized and any(
        marker in normalized for marker in ["devam", "devamsizlik", "devam zorunlulugu", "kactir", "nedir"]
    )


def asks_attendance_limit(query: str) -> bool:
    normalized = normalize_text(query)
    return any(marker in normalized for marker in ["devamsizlik siniri", "devam siniri", "devam zorunlulugu"]) and "yaz okulu" not in normalized


def asks_reported_absence(query: str) -> bool:
    normalized = normalize_text(query)
    return any(marker in normalized for marker in ["raporlu", "rapor"]) and any(
        marker in normalized for marker in ["devamsizlik", "devam", "dusulur", "sayilir"]
    )


def asks_butunleme_exam(query: str) -> bool:
    normalized = normalize_text(query)
    return "butunleme" in normalized and "not" not in normalized


def asks_butunleme_grade_effect(query: str) -> bool:
    normalized = normalize_text(query)
    return "but" in normalized and "not" in normalized and any(marker in normalized for marker in ["ortalama", "etkiler", "gano", "agno"])


def asks_excuse_exam(query: str) -> bool:
    normalized = normalize_text(query)
    return "mazeret" in normalized and "sinav" in normalized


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


def infer_chunk_scope(chunk: Dict) -> str:
    normalized_content = normalize_text(chunk.get("content", ""))
    normalized_url = chunk.get("source_url", "").lower()

    for scope_name, hints in PROGRAM_SCOPE_HINTS.items():
        if any(hint in normalized_content or hint in normalized_url for hint in hints):
            return scope_name

    if any(hint in normalized_content or hint in normalized_url for hint in OTHER_UNIT_HINTS):
        return OTHER_SCOPE

    return GENERAL_SCOPE


def infer_query_scope(query: str) -> str:
    normalized = normalize_text(query)
    for scope_name, hints in PROGRAM_SCOPE_HINTS.items():
        if any(hint in normalized for hint in hints):
            return scope_name
    return ""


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


def is_follow_up_query(query: str) -> bool:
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
    if any(normalized.startswith(marker) for marker in follow_up_markers):
        return True
    if len(tokenize(query)) <= 5 and any(
        marker in normalized
        for marker in ["kac kere", "hangi donemde", "ne zaman", "nasil", "belgeler", "evraklar", "neler"]
    ):
        return True
    return False


def intent_candidate_markers(query: str) -> List[List[str]]:
    marker_groups: List[List[str]] = []

    if asks_staj_duration(query) or asks_staj_count(query) or asks_staj_timing(query):
        marker_groups.extend([["staj", "25 is gunu"], ["bm399", "bm499"], ["zorunlu staj", "25"]])

    if asks_staj_report_submission(query) or asks_post_upload_graduation(query):
        marker_groups.extend([["staj raporu", "sbs"], ["staj raporu", "30 gun"], ["gec teslim", "staj"]])

    if asks_registration_date_or_process(query) or asks_max_akts(query) or asks_upper_course_with_failed_course(query):
        marker_groups.extend(
            [
                ["ders kayit", "danisman onay"],
                ["ekle sil", "ders kayit"],
                ["katki payi", "ogrenim ucreti"],
                ["obs", "ders secimi"],
            ]
        )

    if asks_excuse_exam(query):
        marker_groups.extend(
            [
                ["mazeret sinavi", "3 is gunu"],
                ["mazeret belgeleri", "ogrenci isleri"],
                ["ara sinav", "mazeret sinavi"],
            ]
        )

    if asks_attendance_limit(query) or asks_reported_absence(query) or asks_practical_course_attendance(query):
        marker_groups.extend(
            [
                ["devam zorunlulugu", "yuzde 70"],
                ["uygulamali", "yuzde 80"],
                ["raporlu", "devamsizlik"],
            ]
        )

    if asks_student_document(query) or asks_transcript_document(query) or asks_document_or_student_affairs_contact(query):
        marker_groups.extend(
            [
                ["ogrenci belgesi", "e devlet"],
                ["transkript", "e devlet"],
                ["islak imzali", "ogrenci isleri"],
            ]
        )

    if (
        asks_gano_calculation(query)
        or asks_butunleme_grade_effect(query)
        or asks_course_success_grade(query)
        or asks_required_final_grade(query)
        or asks_butunleme_exam(query)
    ):
        marker_groups.extend(
            [
                ["sinav", "not sistemi"],
                ["butunleme", "basari notu"],
                ["gano", "akts"],
                ["ders basari notu", "olcme"],
            ]
        )

    if asks_cap_gpa_requirement(query):
        marker_groups.append(["cift anadal", "2 72"])
        marker_groups.append(["cift anadal", "yuzde 20"])

    if asks_transfer_dates(query):
        marker_groups.extend([["yatay gecis", "basvuru"], ["yatay gecis", "akademik takvim"]])

    if asks_discipline_regulation_access(query) or asks_disciplinary_scholarship_loss(query):
        marker_groups.extend([["disiplin", "2547"], ["disiplin", "burs"], ["disiplin", "ceza"]])

    if asks_staj_insurance(query):
        marker_groups.extend([["staj", "sigorta"], ["gonullu staj", "sigorta"], ["zorunlu staj", "sigorta"]])

    if asks_makeup_exam_with_missing_internship(query):
        marker_groups.extend([["tek", "cift", "staj"], ["staj dersi", "yz"], ["kayitlanmamis", "hakki yoktur"]])

    if asks_external_summer_school_course(query) or asks_yaz_okulu_equivalence_approval(query):
        marker_groups.extend([["yaz okulu", "esdeger"], ["yaz okulu", "baska universite"], ["yaz okulu", "bolum baskanligi"]])

    if asks_graduation_with_incomplete_internship(query) or asks_graduation_requirements(query):
        marker_groups.extend([["mezuniyet", "akademik yukumluluk"], ["diploma", "mezun"], ["mezun", "butun calismalari"]])

    return marker_groups
