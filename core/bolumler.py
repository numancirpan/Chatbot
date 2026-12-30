"""Secilmis kaynak listesi olan bolumler: tek yerden (data/bolum_kaynaklari.json) tanimlanir.

Neden: yeni bolum icin core/intents.py'de dort ayri sozluge, etiket dosyasina ve teste elle satir eklemek
gerekiyordu; biri unutulunca bolum yarim taniniyordu. Artik bolumun adi, fakultesi, sitesi, ders kodlari ve
durumu listede yazar; core/intents.py ve core/etiketler.py buradan okur.

Alanlar:
  ad            ogrencinin gordugu ad ("Endüstri Mühendisliği")
  fakulte       bagli oldugu fakultenin kisa adi ("muhendislik" -> muhendislik_fakultesi,
                "sanat_tasarim_mimarlik" -> sanat_tasarim_mimarlik_fakultesi)
  site          bolum sitesinin sunucu adi; bolumun ayri sitesi yoksa fakulte sitesindeki sayfasi
                ("stf.duzce.edu.tr/sayfa/0a92"), yoksa ayni sitedeki bolumler birbirine karisir
  ders_kodlari  ders kodu on ekleri (["MM"]); ders planindan ya da siteden dogrulanmadan yazilmaz
  soruda        (istege bagli) soruda bolumu anan ek kelimeler
  durum         "hazirlik": verisi eklendi ya da ekleniyor, kendi testini gecmedi, arayuzde secenek kapalidir.
                "acik": testi gecti. Iki durumda da belgeleri yalniz o bolum secilince ya da soruda anilinca gelir.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Dict, List

from core.text import normalize_text

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPARTMENTS_FILE = os.path.join(ROOT_DIR, "data", "bolum_kaynaklari.json")
STATES = ("hazirlik", "acik")


@lru_cache(maxsize=1)
def _listing() -> Dict[str, Dict]:
    try:
        with open(DEPARTMENTS_FILE, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        print(f"UYARI: {DEPARTMENTS_FILE} bulunamadi; listedeki bolumler taninmiyor.")
        return {}


def departments() -> Dict[str, Dict]:
    """Bolum adi -> tanimi. Dosya yoksa bos: bot durmaz, yalniz elle yazili bolumleri tanir."""
    return _listing().get("bolumler", {})


def faculties() -> Dict[str, Dict]:
    """Ortak belgeleri listelenen fakulteler ("genel" altindaki <fakulte>_fakultesi girisleri).

    durum "hazirlik": fakultenin duyurusu ve formu yalniz o fakultenin ogrencisine ya da fakulte anilinca gelir.
    Yoksa bolum secmeden "mazeret sınavına nasıl başvururum" diyene 14 fakultenin ayri duyurusu cikar."""
    return {unit: info for unit, info in _listing().get("genel", {}).items() if unit.endswith("_fakultesi")}


def listed_sources() -> List[str]:
    """Elle secilmis butun kaynaklarin adresleri: bolumler, fakulteler ve universite geneli."""
    units = [*departments().values(), *_listing().get("genel", {}).values()]
    return [source["adres"] for info in units for source in info["kaynaklar"]]


def spoken_names(name: str) -> List[str]:
    """Bolumun adinin soruda sayildigi bicimler.

    Tek kelimelik adlar gunluk kelimedir ("resim yükleyemiyorum", "müzik kulübü", "tarih"): yalniz bolum ya da
    ogrencisi olarak anilinca sayilir ("Resim bölümü", "müzik öğrencisiyim", "resim okuyorum")."""
    name = normalize_text(name)
    return [name] if " " in name else [f"{name} bolum", f"{name} ogrenci", f"{name} okuyor"]


def hints(info: Dict) -> List[str]:
    """Metinde ya da adreste bolumu tanitan sozler: site adi, bolumun adi ve varsa ek kelimeler."""
    return [info["site"], *spoken_names(info["ad"]), *info.get("soruda", [])]


def label_units() -> Dict[str, Dict]:
    """Etiket agacindaki karsiliklari (data/belge_etiketleri.json "birimler" biciminde)."""
    return {
        unit: {
            "ad": info["ad"],
            "ust": f"{info['fakulte']}_fakultesi",
            # "Endüstri Mühendisi", "Endüstri Mühendisliğinde": eki degisen adi da tanisin
            "soruda": [*(name.replace("muhendisligi", "muhendis") for name in spoken_names(info["ad"])),
                       *info.get("soruda", [])],
        }
        for unit, info in departments().items()
    }


def in_preparation(unit: str) -> bool:
    return {**faculties(), **departments()}.get(unit, {}).get("durum") == "hazirlik"
