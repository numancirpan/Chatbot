"""Belge etiketleri: her belgenin duzeyi, birimi ve konusu (data/belge_etiketleri.json).

Neden ayri dosya: duzey ve birim veride yoktu; kod her soruda belgenin basligindan tahmin ediyordu
(core/intents.py names_other_level, belongs_to_other_faculty). Etiketler elle kontrol edildi ve
chunks.json'a yazilmadi, cunku o dosya her taramada bastan uretiliyor; ayri dosya taramadan etkilenmez.

Belge adresiyle taninir (document_key): icerik degisse de etiket kalir. Etiketi olmayan belge icin
label_for None doner; o belge saklanmaz.

Kullanildigi yer: core/sources.py her parcaya belgesinin etiketini ekler ("etiket" alani),
core/intents.py aramada saklama ve geri plana alma kararini bu etiketten verir.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Dict, FrozenSet, List, Optional, Tuple
from urllib.parse import urldefrag, urlparse

from core.bolumler import faculties, in_preparation, label_units
from core.doc_urls import document_guid
from core.text import normalize_text

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS_FILE = os.path.join(ROOT_DIR, "data", "belge_etiketleri.json")

UNIVERSITY = "universite"
UNDERGRADUATE = "lisans"
INTERNATIONAL = "uluslararasi"
AUDIENCES = (INTERNATIONAL,)

# /sayfa/4a82/staj, /duyuru/4266/fakultemz-...: sayfayi kimlik tanitir, arkasindaki ad degisebilir.
_PAGE_PATH = re.compile(r"^/(sayfa|duyuru)/([0-9a-z]+)(?:/|$)")


@dataclass(frozen=True)
class DocumentLabel:
    title: str
    levels: FrozenSet[str]  # "on_lisans", "lisans", "lisansustu"; duzey anmayan belgede ucu birden
    units: FrozenSet[str]  # belge kimin icin gecerli: "universite", fakulte ya da bolum
    topic: str
    reason: str
    audience: str = ""  # "uluslararasi": yalniz yabanci uyruklu / uluslararasi ogrenciler icin; bos: herkes
    # Belge yalniz ozel bir ogrenci grubu ya da program icinse (hazirlik sinifi, TOMER, mikro yeterlilik, azami sure
    # sonu ek sure...) o grubu adlandiran kelimeler (kucuk harf, Turkce harfsiz, kelime basi). Soru bunlardan
    # birini anmazsa belge aramada geri plana alinir. Bos: belge herkes icin.
    named_only: Tuple[str, ...] = ()
    # Ayni konuyu duzenleyen daha yeni tarihli ust belgeler: (baslik, tarih). Doluysa bu belgenin metni onlardan
    # eskidir; cevapta degerler farkliysa ust belgeninki kural sayilir (cevap isteminde kanit notu olarak gider).
    newer_rules: Tuple[Tuple[str, str], ...] = ()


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


def label_key(url: str) -> str:
    """Etiket anahtari: belge kimligi, adreste "#bolum" varsa onunla birlikte (bkz. Labels.label_for)."""
    fragment = urldefrag(str(url or "").strip())[1].lower()
    return document_key(url) + (f"#{fragment}" if fragment else "")


class Labels:
    def __init__(self, data: Dict):
        self.units: Dict[str, Dict] = data["birimler"]
        self.documents: Dict[str, DocumentLabel] = {}
        for item in data["belgeler"]:
            label = DocumentLabel(
                title=item["baslik"],
                levels=frozenset(item["duzey"]),
                units=frozenset(item["birim"]),
                topic=item["konu"],
                reason=item["dayanak"],
                audience=item.get("hedef", ""),
                named_only=tuple(item.get("yalniz_anilinca", [])),
            )
            for url in [item["adres"], *item.get("kopyalar", [])]:
                self.documents[label_key(url)] = label
        # Ust belge basligi kendi etiketinden okunur (iki yerde yazilip ayrismasin); once butun etiketler okunmali.
        for item in data["belgeler"]:
            newer = tuple(
                (self.documents[label_key(ref["adres"])].title, ref["tarih"])
                for ref in item.get("yeni_ust_belge", [])
                if label_key(ref["adres"]) in self.documents
            )
            if newer:
                for url in [item["adres"], *item.get("kopyalar", [])]:
                    self.documents[label_key(url)] = replace(self.documents[label_key(url)], newer_rules=newer)

    def label_for(self, url: str) -> Optional[DocumentLabel]:
        """Belgenin etiketi. "#bolum" icin ayri etiket yazildiysa o, yoksa belgenin kendi etiketi.

        Ayri etiket: bir bolum icin resmi belgelerden derlenen soru-cevap asil belgenin adresini tasir
        (ogrenci kaynaga basinca onu acar), ama yalniz o bolumun ogrencisine gosterilir.
        """
        return self.documents.get(label_key(url)) or self.documents.get(document_key(url))

    def label_for_chunk(self, chunk: Dict) -> Optional[DocumentLabel]:
        """Parcanin etiketi. alt_urls: ayni metin baska belgede de var ve noise_audit ikisini bu parcada
        birlestirmis; o belgelerin birim ve duzeyleri de eklenir ki ortak metin tek belgeye baglanip saklanmasin."""
        label = self.label_for(chunk.get("source_url", ""))
        if label is None:
            return None
        for url in chunk.get("alt_urls", []):
            other = self.label_for(url)
            if other is not None:
                label = replace(label, levels=label.levels | other.levels, units=label.units | other.units)
        return label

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

    def only_when_chosen(self, label: DocumentLabel) -> bool:
        """Belge yalniz kaynak listesindeki bolumlerin mi (data/bolum_kaynaklari.json)? Bolumu secmeyen ogrenciye
        gelmez. Yalniz hazirliktaki bolumler saklanirken bes bolum acilinca yedi bolumun benzer staj, ders kaydi ve
        mezuniyet sayfalari birbirinin onune gecti: bolum secili degilken K1 %90,4'ten %81,9'a dustu (30 Ara)."""
        return all(self.units[unit].get("listede") or self.units[unit].get("hazirlik") for unit in label.units)

    def named_in(self, label: DocumentLabel, query: str) -> bool:
        """Soru belgenin birimlerinden birini aniyor mu ("Orman Fakültesi stajı kaç gün")?"""
        padded = f" {normalize_text(query)}"
        return any(f" {word}" in padded for unit in label.units for word in self.units[unit].get("soruda", []))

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
        if "hedef" in item and item["hedef"] not in AUDIENCES:
            errors.append(f"{where}: taninmayan hedef '{item['hedef']}'")
        words = item.get("yalniz_anilinca", [])
        if words is not None and not isinstance(words, list):
            errors.append(f"{where}: yalniz_anilinca liste olmali")
        else:
            bad = [w for w in words or [] if not w or w != normalize_text(w).strip()]
            if bad:
                errors.append(f"{where}: yalniz_anilinca kelimesi normal yazilmamis {bad} (kucuk harf, Turkce harfsiz)")
        for ref in item.get("yeni_ust_belge", []):
            if not ref.get("tarih"):
                errors.append(f"{where}: yeni_ust_belge tarihsiz")
            if label_key(ref.get("adres", "")) not in {label_key(other["adres"]) for other in data["belgeler"]}:
                errors.append(f"{where}: yeni_ust_belge etiketli degil ({ref.get('adres', '')})")
        if item.get("konu") not in topics:
            errors.append(f"{where}: taninmayan konu '{item.get('konu')}'")
        if not item.get("dayanak"):
            errors.append(f"{where}: dayanak bos")
        for url in [item.get("adres", ""), *item.get("kopyalar", [])]:
            key = label_key(url)
            if key in seen:
                errors.append(f"{where}: ayni belge iki kez yazilmis ({seen[key]})")
            seen[key] = where
    return errors


def read_labels_file(path: str = LABELS_FILE) -> Dict:
    """Etiket dosyasi; birimlere kaynak listesindeki bolumler eklenir (core/bolumler.py). Dosyada elle yazilmis
    birimin adi ve kelimeleri korunur, "hazirlik" isareti her zaman listedeki durumdan gelir."""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    for unit, listed in label_units().items():
        info = data["birimler"].setdefault(unit, listed)
        info.pop("hazirlik", None)
        info["listede"] = True
        if in_preparation(unit):
            info["hazirlik"] = True
    for unit in faculties():
        if unit in data["birimler"] and in_preparation(unit):
            data["birimler"][unit]["hazirlik"] = True
    return data


def load_labels(path: str = LABELS_FILE) -> Labels:
    return Labels(read_labels_file(path))


@lru_cache(maxsize=1)
def document_labels() -> Labels:
    """Botun kullandigi etiketler; dosya bir kez okunur. Dosya yoksa bot durmaz: uyari yazar, hicbir belge
    etiketli sayilmaz ve arama basliktan tahmine doner (or. Docker'in vektor hazirlama asamasinda dosya yoktur)."""
    try:
        return load_labels()
    except FileNotFoundError:
        print(f"UYARI: {LABELS_FILE} bulunamadi; belge etiketleri kullanilmiyor.")
        return Labels({"birimler": {}, "belgeler": []})
