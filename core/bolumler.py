"""Secilmis kaynak listesi olan bolumler: tek yerden (data/bolum_kaynaklari.json) tanimlanir.

Neden: yeni bolum icin core/intents.py'de dort ayri sozluge, etiket dosyasina ve teste elle satir eklemek
gerekiyordu; biri unutulunca bolum yarim taniniyordu. Artik bolumun adi, fakultesi, sitesi, ders kodlari ve
durumu listede yazar; core/intents.py ve core/etiketler.py buradan okur.

Alanlar:
  ad            ogrencinin gordugu ad ("Endüstri Mühendisliği")
  fakulte       bagli oldugu fakultenin tek kelimelik adi ("muhendislik" -> muhendislik_fakultesi)
  site          bolum sitesinin sunucu adi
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
def departments() -> Dict[str, Dict]:
    """Bolum adi -> tanimi. Dosya yoksa bos: bot durmaz, yalniz elle yazili bolumleri tanir."""
    try:
        with open(DEPARTMENTS_FILE, "r", encoding="utf-8") as handle:
            return json.load(handle)["bolumler"]
    except FileNotFoundError:
        print(f"UYARI: {DEPARTMENTS_FILE} bulunamadi; listedeki bolumler taninmiyor.")
        return {}


def hints(info: Dict) -> List[str]:
    """Metinde ya da adreste bolumu tanitan sozler: site adi, bolumun adi ve varsa ek kelimeler."""
    return [info["site"], normalize_text(info["ad"]), *info.get("soruda", [])]


def label_units() -> Dict[str, Dict]:
    """Etiket agacindaki karsiliklari (data/belge_etiketleri.json "birimler" biciminde)."""
    return {
        unit: {
            "ad": info["ad"],
            "ust": f"{info['fakulte']}_fakultesi",
            # "Endüstri Mühendisi", "Endüstri Mühendisliğinde": eki degisen adi da tanisin
            "soruda": [normalize_text(info["ad"]).replace("muhendisligi", "muhendis"), *info.get("soruda", [])],
        }
        for unit, info in departments().items()
    }


def in_preparation(unit: str) -> bool:
    return departments().get(unit, {}).get("durum") == "hazirlik"
