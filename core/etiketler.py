"""Belge etiketleri: her belgenin duzeyi, birimi ve konusu (data/belge_etiketleri.json).

Neden ayri dosya: duzey ve birim veride yoktu; kod her soruda belgenin basligindan tahmin ediyordu
(core/intents.py names_other_level, belongs_to_other_faculty). Etiketler elle kontrol edildi ve
chunks.json'a yazilmadi, cunku o dosya her taramada bastan uretiliyor; ayri dosya taramadan etkilenmez.

Belge adresiyle taninir (document_key): icerik degisse de etiket kalir. Etiketi olmayan belge icin
label_for None doner; o belge saklanmaz.

Bu modul yalniz okur ve cevap verir: "bu belge su bolumun ogrencisini ilgilendirir mi?" Aramaya
baglanmasi ayri bir degisikliktir.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional
from urllib.parse import urldefrag, urlparse

from core.doc_urls import document_guid

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS_FILE = os.path.join(ROOT_DIR, "data", "belge_etiketleri.json")

UNIVERSITY = "universite"
UNDERGRADUATE = "lisans"

# /sayfa/4a82/staj, /duyuru/4266/fakultemz-...: sayfayi kimlik tanitir, arkasindaki ad degisebilir.
_PAGE_PATH = re.compile(r"^/(sayfa|duyuru)/([0-9a-z]+)(?:/|$)")


@dataclass(frozen=True)
class DocumentLabel:
    title: str
    levels: FrozenSet[str]  # "on_lisans", "lisans", "lisansustu"; duzey anmayan belgede ucu birden
    units: FrozenSet[str]  # belge kimin icin gecerli: "universite", fakulte ya da bolum
    topic: str
    reason: str


def document_key(url: str) -> str:
    """Belgenin degismeyen kimligi: dosya adresinde GUID, site sayfasinda site + sayfa numarasi.

    "#bolum" atilir: ayni yonetmelige elle eklenmis ozet parcalari yonetmeligin etiketini alir.
    """
    guid = document_guid(url)
    if guid:
        return f"belge:{guid}"
    parsed = urlparse(urldefrag(str(url or "").strip())[0])
    host = parsed.netloc.lower().removeprefix("www.")
    path = parsed.path.rstrip("/").lower()
    page = _PAGE_PATH.match(path)
    return f"{host}/{page.group(1)}/{page.group(2)}" if page else f"{host}{path}"


class Labels:
    def __init__(self, data: Dict):
        self.units: Dict[str, Dict] = data["birimler"]
        self.documents: Dict[str, DocumentLabel] = {
            document_key(item["adres"]): DocumentLabel(
                title=item["baslik"],
                levels=frozenset(item["duzey"]),
                units=frozenset(item["birim"]),
                topic=item["konu"],
                reason=item["dayanak"],
            )
            for item in data["belgeler"]
        }

    def label_for(self, url: str) -> Optional[DocumentLabel]:
        return self.documents.get(document_key(url))

    def unit_chain(self, unit: str) -> List[str]:
        """Birim ve bagli oldugu ust birimler: bolum, fakultesi, universite. Taninmayan birimde bos."""
        chain: List[str] = []
        while unit in self.units and unit not in chain:
            chain.append(unit)
            unit = self.units[unit].get("ust") or ""
        return chain

    def applies_to_unit(self, label: Optional[DocumentLabel], unit: str) -> bool:
        """Belge bu bolumun ogrencisini ilgilendirir mi (kendi bolumu, fakultesi ya da butun universite)?

        Etiketi olmayan belge ve taninmayan bolum icin True: bilmedigimiz bir sey yuzunden belge saklanmaz.
        """
        chain = self.unit_chain(unit)
        if label is None or not chain:
            return True
        return bool(label.units & set(chain))

    def applies_to_level(self, label: Optional[DocumentLabel], level: str = UNDERGRADUATE) -> bool:
        return label is None or level in label.levels


def label_errors(data: Dict) -> List[str]:
    """Dosyadaki yazim hatalari: taninmayan deger, bos alan, iki kez yazilmis belge. Testler bos liste bekler."""
    errors: List[str] = []
    units, levels, topics = data["birimler"], data["duzeyler"], data["konular"]
    for name, unit in units.items():
        parent = unit.get("ust")
        if (parent is None) != (name == UNIVERSITY) or (parent is not None and parent not in units):
            errors.append(f"birim {name}: ust birim gecersiz ({parent})")
    seen: Dict[str, str] = {}
    for item in data["belgeler"]:
        where = f"{item.get('baslik', '')} <{item.get('adres', '')}>"
        for field, allowed in (("duzey", levels), ("birim", units)):
            values = item.get(field) or []
            if not values:
                errors.append(f"{where}: {field} bos")
            errors += [f"{where}: taninmayan {field} '{value}'" for value in values if value not in allowed]
        if item.get("konu") not in topics:
            errors.append(f"{where}: taninmayan konu '{item.get('konu')}'")
        if not item.get("dayanak"):
            errors.append(f"{where}: dayanak bos")
        key = document_key(item.get("adres", ""))
        if key in seen:
            errors.append(f"{where}: ayni belge iki kez yazilmis ({seen[key]})")
        seen[key] = where
    return errors


def read_labels_file(path: str = LABELS_FILE) -> Dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_labels(path: str = LABELS_FILE) -> Labels:
    return Labels(read_labels_file(path))
