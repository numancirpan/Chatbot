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
