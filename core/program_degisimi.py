"""Bolumun yeni yayimladigi sinav ya da ders programi, bizdeki dosyadan baska bir dosya mi?

Programlarin tablosu PDF'ten okunup elle denetlenerek veriye girer; bolum programi yenileyince bizdeki tablo
eskir ve bot eski gunu soyler (30 Aralik 2026: Biyomedikal finallerini 28 Aralik'ta yeniden yayimlamisti).
Duyuru sayfasindaki dosyanin kimligi ile etiketli belgelerimizin kimligi karsilastirilir. Dosyanin ici okunmaz,
veri degismez: bot eski tabloyu kullanirken uyarir (core/duyuru_arama.py), sabah taramasi da Numan'a sorar
(pipeline/degisim_bildir.py).
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Dict, FrozenSet, List, NamedTuple, Tuple

from core.doc_urls import document_guid
from core.text import normalize_text

PROGRAM_TOPIC = "ders_sinav_programi"
CURRENT_DAYS = 30  # veride hic olmayan program yalniz bu kadar yeniyse sorulur; gecmis vize programi sorulmaz

GRADUATE = re.compile(r"\b(?:lisansustu\w*|yuksek lisans\w*|yl|doktora\w*|abd|anabilim dali\w*)\b")
_KINDS = (  # ilk uyan; "Vize Mazeret Sınav Programı" mazerettir, "Azami Süre Sonu Sınavları" hicbiri degildir
    ("diger", re.compile(r"\b(?:tek cift|azami|ek sure|muafiyet|butunleme)\b")),
    ("mazeret", re.compile(r"\bmazeret")),
    ("final", re.compile(r"\b(?:final|donem sonu sinav|yariyil sonu sinav)")),
    ("ara sınav", re.compile(r"\b(?:ara sinav|vize)")),
    ("ders", re.compile(r"\bders program")),
)
_YEAR = re.compile(r"\b20(\d\d) (?:20)?(\d\d)\b")
_TERM = re.compile(r"\b(guz|bahar|yaz)\b")


class Program(NamedTuple):
    kind: str  # "final", "ara sınav", "ders"
    year: str  # "26 27"; baslikta yoksa bos
    term: str  # "guz", "bahar", "yaz"; yoksa bos


class Change(NamedTuple):
    unit: str
    unit_name: str
    kind: str
    title: str  # duyurunun basligi
    url: str  # duyurunun adresi
    day: str  # YYYY-AA-GG, duyurunun son guncellemesi
    old: FrozenSet[str]  # bizdeki belge kimlikleri; bos: bu program veride yok
    new: Tuple[str, ...]  # duyurudaki belge kimlikleri; bos: dosya Google tablosunda
    same_file: bool = False  # dosya adresi ayni ama sayfa, ilk gorulmesinden sonra yenilenmis: ici degismis olabilir

    @property
    def key(self) -> str:
        """Ayni degisiklik iki kez sorulmasin diye. "Veride yok" ile "bizdeki eskidi" ayri sorulardir: bolumun
        verisi sonradan eski dosyayla eklenirse yeniden sorulur."""
        host, code = self.url.split("/")[2], self.url.split("/")[4]
        what = self.day if self.same_file or not self.new else ",".join(self.new)
        return f"{host}/{code}:{what}" if self.old else f"{host}/{code}:yok:{what}"


def program_of(title: str) -> Program | None:
    """Basligin anlattigi program; program degilse, lisansustuyse ya da izlenmeyen turdense None."""
    text = normalize_text(title)
    if "program" not in text and "takvim" not in text or GRADUATE.search(text):
        return None
    kind = next((name for name, pattern in _KINDS if pattern.search(text)), "")
    if kind not in {"final", "ara sınav", "ders"}:
        return None
    year, term = _YEAR.search(text), _TERM.search(text)
    return Program(kind, " ".join(year.groups()) if year else "", term[1] if term else "")


def _same(a: Program, b: Program) -> bool:
    return a.kind == b.kind and all(not x or not y or x == y for x, y in ((a.year, b.year), (a.term, b.term)))


def program_changes(announcements: Dict[str, Any], labels: Any, today: date) -> List[Change]:
    """Duyurulardaki guncel programlardan bizdekiyle ayni olmayanlar. Her bolum ve tur icin en yeni duyuru sayilir."""
    stored: Dict[str, List[Tuple[Program, str]]] = {}
    for key, label in labels.documents.items():
        program = program_of(label.title) if key.startswith("belge:") and label.topic == PROGRAM_TOPIC else None
        for unit in label.units if program else ():
            stored.setdefault(unit, []).append((program, key.removeprefix("belge:")))
    oldest = (today - timedelta(days=CURRENT_DAYS)).isoformat()
    changes = []
    for site in announcements.get("siteler", []):
        if len(site["bolumler"]) != 1:
            continue
        unit, seen = site["bolumler"][0], []
        for item in sorted(site["duyurular"], key=lambda i: max(i["yayin"], i["guncelleme"]), reverse=True):
            program, day = program_of(item["baslik"]), max(item["yayin"], item["guncelleme"])[:10]
            if program is None or any(_same(program, other) for other in seen):
                continue
            seen.append(program)
            files = tuple(dict.fromkeys(filter(None, (document_guid(link["adres"]) for link in item["ekler"]))))
            old = frozenset(guid for other, guid in stored.get(unit, []) if _same(program, other))
            same = bool(old & set(files))
            renewed = same and bool(item.get("ilk_gorulme")) and day > item["ilk_gorulme"][:10]
            if (same and not renewed) or (not old and day < oldest) or (old and not files):
                continue
            changes.append(Change(unit, site["ad"], program.kind, item["baslik"], item["adres"], day, old, files, same))
    return changes
