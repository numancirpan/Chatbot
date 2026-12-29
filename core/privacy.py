"""Saklanan metinlerdeki kisisel bilgi: maskeleme ve saklama suresi (KVKK).

Soru ve cevap kaydi (core/question_log.py) ile geri bildirim (core/feedback.py) metni diske yazmadan once
mask() ile gecirir. Isim ve adres gibi kalibi olmayan bilgiler yakalanamaz; bu yuzden sohbet
ekraninda ayrica "kisisel bilgi yazmayin" denir.
"""

from __future__ import annotations

import re

RETENTION_DAYS = 90

EMAIL = "[e-posta]"
PHONE = "[telefon]"
NUMBER = "[numara]"

_EMAIL = re.compile(r"[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63})+")
_IBAN = re.compile(r"\bTR\d{2}(?: ?\d{4}){5} ?\d{2}\b", re.IGNORECASE)
_CARD = re.compile(r"(?<!\d)\d{4}([ -])\d{4}\1\d{4}\1\d{4}(?!\d)")
# 0532 123 45 67, +90 (532) 123 45 67, 0380-542-1133, 5321234567
_PHONE = re.compile(
    r"(?<!\d)(?:\+?90[ .-]{0,2}|0[ .-]{0,2})?\(?[2-5]\d{2}\)?[ .-]{0,2}\d{3}[ .-]{0,2}\d{2}[ .-]{0,2}\d{2}(?!\d)"
)
# Ogrenci no, bitisik yazilmis T.C. kimlik no ve benzerleri. En uzun masum sayi yil araligi ya da
# tarihtir; onlar da ayracli yazilir (2026-2027, 12.10.2026), bu yuzden 7 bitisik rakam guvenli sinir.
_LONG_NUMBER = re.compile(r"\d{7,}")
_SPACED_ID = re.compile(r"(?<!\d)[1-9](?:[ .-]?\d){10}(?!\d)")


def _is_national_id(digits: str) -> bool:
    """T.C. kimlik numarasinin son iki hanesi ilk hanelerden hesaplanir."""
    d = [int(ch) for ch in digits]
    return (sum(d[0:9:2]) * 7 - sum(d[1:8:2])) % 10 == d[9] and sum(d[:10]) % 10 == d[10]


def _mask_spaced_id(match: re.Match[str]) -> str:
    # Bosluklu 11 rakam tarih araligi da olabilir; yalniz denetim hanesi tutan numara maskelenir.
    return NUMBER if _is_national_id(re.sub(r"\D", "", match[0])) else match[0]


def _mask_phone(match: re.Match[str]) -> str:
    # 5 ile baslamayan bitisik 10 rakam telefondan cok ogrenci numarasidir; ikisi de maskelenir, etiketi degisir.
    digits = match[0]
    return NUMBER if digits.isdigit() and len(digits) == 10 and digits[0] != "5" else PHONE


def mask(text: str) -> str:
    """E-posta, telefon, T.C. kimlik no, ogrenci no, IBAN ve kart numarasini etiketle degistirir."""
    text = _EMAIL.sub(EMAIL, text)
    text = _IBAN.sub(NUMBER, text)
    text = _CARD.sub(NUMBER, text)
    text = _SPACED_ID.sub(_mask_spaced_id, text)
    text = _PHONE.sub(_mask_phone, text)
    return _LONG_NUMBER.sub(NUMBER, text)


def has_personal_data(text: str) -> bool:
    """Metinde maskelenecek bir sey ya da onceki maskelemeden kalan bir etiket var mi?"""
    return mask(text) != text or any(label in text for label in (EMAIL, PHONE, NUMBER))
