"""Kanitin basina konan kisa notlar: gecmis donemin duyurusu ve ulke genelindeki cerceve yonetmelik.

Istemdeki genel kurallar ("once bolum, sonra fakulte, en son ulke yonetmeligi"; "gecen yilin tarihini yazma") vardi ama
model 20 kaynagin arasinda hangisinin hangi turden oldugunu basliktan cikarmiyordu. Kosu 37'de (1 Ocak) final mazereti
sorusuna gecen yilin duyurusu, mesleki egitim sorularina fakultenin yonergesi yerine cerceve yonetmelik cevap oldu.
"""
import datetime
import re
from typing import Dict, List, Optional

from core.etiketler import UNIVERSITY
from core.text import normalize_text

_YEARS = re.compile(r"\b(20\d\d)\s*-\s*(20\d\d)\b")
_PERIOD = re.compile(r"\b(?:guz|bahar|yaz\w*|takvimi|egitim ogretim yili)\b")
# Kayit yilina gore degisen plan ve mufredat eskimez: 2021 girisli ogrenci hala o plandan sorumlu.
_STILL_VALID = re.compile(r"\b(?:girisli\w*|plani|mufredat\w*|icerik\w*|yonerge\w*|yonetmelik\w*)\b")


def academic_year_start(now: Optional[datetime.datetime] = None) -> int:
    """Bugunku egitim-ogretim yilinin ilk yili (Eylul'de degisir; Turkiye saatiyle)."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    local = now.astimezone(datetime.timezone(datetime.timedelta(hours=3)))
    return local.year if local.month >= 9 else local.year - 1


def past_period_note(title: str, now: Optional[datetime.datetime] = None) -> str:
    years = _YEARS.search(title or "")
    if not years or int(years[1]) >= academic_year_start(now):
        return ""
    text = normalize_text(title)
    if _STILL_VALID.search(text) or not _PERIOD.search(text):
        return ""
    return (
        f"Not: Bu belge {years[1]}-{years[2]} dönemi içindir, o dönem bitti. Soru o yılı sormuyorsa buradaki tarihi bu dönemin "
        "tarihi gibi yazma; aynı konuda yönetmelikte kural ya da bu yılın belgesi varsa cevabı yalnız ondan kur.\n"
    )


def framework_note(item: Dict, evidence: List[Dict]) -> str:
    """Cerceve yonetmelik, yaninda fakultenin ya da bolumun kendi yonergesi varsa ona gore ikinci sirada kalir."""
    if "cerceve yonetmeli" not in normalize_text(item.get("source_title") or ""):
        return ""
    for other in evidence:
        label = other.get("etiket")
        title = other.get("source_title") or ""
        if label is not None and UNIVERSITY not in label.units and "yonerge" in normalize_text(title):
            return (
                f"Not: Bu yönetmelik bütün üniversiteler için genel çerçevedir. Aynı konuyu {title} de düzenliyorsa cevabı o "
                "yönergeye göre kur; buradaki genel izin o yönergenin sınırını ya da yasağını kaldırmaz.\n"
            )
    return ""


# "Yemek Bursu", "YÖK Destek Bursu", "Türkiye Bursları": her burs ayri programdir, kosulu ve belgesi yalniz kendisine aittir.
_SCHOLARSHIP = re.compile(r"((?:[A-ZÇĞİÖŞÜ][\wçğıöşü]*\s+){0,2}Burs(?:u|ları)\b)")


def scholarship_note(title: str, query: str) -> str:
    """Soru genel "burs" diyor, belge tek bir bursu anlatiyor: belgenin hangi burs icin oldugu basina yazilir.

    Istemde ayni kural vardi ("yalniz bir turunu anlatiyorsa turu ilk cumlede soyle"), cevap yine yemek bursunun
    belgelerini butun burslarinmis gibi saydi (kosu 37). Soru o bursu adiyla soruyorsa not cikmaz.
    """
    found = _SCHOLARSHIP.search(title or "")
    asked = normalize_text(query)
    if not found or not re.search(r"\bburs", asked):
        return ""
    name = re.sub(r"^(?:Üniversitesi|Öğrenci|Ücretsiz)\s+", "", found[1]).strip()
    special = [word for word in normalize_text(name).split() if not word.startswith("burs")]
    if not special or any(re.search(rf"\b{re.escape(word[:5])}", asked) for word in special):
        return ""
    return (
        f"Not: Bu belge yalnız {name} içindir. Buradaki koşulu, belgeyi ya da tarihi yazarsan bunun {name} için olduğunu aynı "
        "cümlede söyle; başka bursların koşulunun ayrı olduğunu ekle.\n"
    )


def outdated_page_line(evidence: List[Dict]) -> str:
    """Sorunun hemen ustundeki hatirlatma: eskimis sayfa ile onu yenileyen yonerge birlikte kanittaysa.

    Sayfanin basindaki not 20 kaynagin arasinda kaliyordu; takip sorusunda cevap yine eski degere gore kuruldu (kosu 37).
    """
    groups: Dict[tuple, List[int]] = {}
    for index, item in enumerate(evidence, start=1):
        newer = {normalize_text(title) for title, _ in getattr(item.get("etiket"), "newer_rules", ()) or ()}
        sources = tuple(
            n for n, other in enumerate(evidence, start=1)
            if normalize_text(other.get("source_title") or "") in newer
        )
        if sources:
            groups.setdefault(sources, []).append(index)
    lines = []
    for sources, old in groups.items():
        current, outdated = (", ".join(f"[Kaynak {n}]" for n in numbers) for numbers in (sources, old))
        lines.append(
            f"{outdated} eskidir; aynı konunun güncel kuralı {current} içindedir. Sonucu (evet, hayır, kim, kaç) güncel kuralın "
            f"koşuluna ve istisnasına göre yaz; {outdated} farklı bir değer veriyorsa onu yalnız sayfanın adıyla ayrıca belirt."
        )
    return "\n".join(lines) + "\n\n" if lines else ""
