"""Metin araclari: Turkce karakter normallestirme, kelimelere bolme, bozuk kodlama onarimi."""

import re
import unicodedata
from typing import List


GREETING_PATTERN = re.compile(r"^\s*(?:say[ıi]n\s+[öo][gğ]rencimiz|dear\s+student)\s*,?\s*", re.IGNORECASE)


# LLM kurala ragmen kapanis ekliyor; satir sonundaki "Saygilarimla/Saygilarimizla" her bicimiyle silinir.
CLOSING_PATTERN = re.compile(r"\s*sayg[ıi]lar[ıi]m(?:[ıi]z)?la\W*$", re.IGNORECASE)


SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")


_NON_ASCII = re.compile(r"[^\x00-\x7f]")


def normalize_text(text: str) -> str:
    translation_table = str.maketrans(
        {
            "ç": "c",
            "ğ": "g",
            "ı": "i",
            "İ": "i",
            "ö": "o",
            "ş": "s",
            "ü": "u",
            "Ç": "c",
            "Ğ": "g",
            "Ö": "o",
            "Ş": "s",
            "Ü": "u",
        }
    )
    text = text.translate(translation_table).lower()
    text = unicodedata.normalize("NFKD", text)
    # Yalniz ASCII disi harflere bakilir: birlesen isaret silinir, otekiler zaten asagida bosluk olur.
    text = _NON_ASCII.sub(lambda match: "" if unicodedata.combining(match[0]) else " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def capitalize_first(text: str, language: str = "tr") -> str:
    """Cevabin ilk harfini buyutur: "evet, ..." -> "Evet, ...", "istediğiniz" -> "İstediğiniz".

    Yalniz ilk harf degisir; bastaki kalin yazi isareti (**) atlanir. "e-Devlet", "obs.duzce.edu.tr" gibi
    yazimi sabit adlar, tirnakla baslayan alinti ve [Kaynak n] etiketi oldugu gibi kalir.
    """
    match = re.match(r"\s*[*_]*(?=[^\W\d_])(?!\w-|\S*\w[.@/:]\w)", text)
    if not match:
        return text
    index = match.end()
    letter = text[index]
    upper = "İ" if letter == "i" and language == "tr" else letter.upper()
    return text[:index] + upper + text[index + 1 :]


def tokenize(text: str) -> List[str]:
    return normalize_text(text).split()


def repair_text_encoding(text: str) -> str:
    repaired = text
    suspicious_markers = ("Ã", "Ä", "Å", "Â")
    for _ in range(3):
        if not any(marker in repaired for marker in suspicious_markers):
            break
        try:
            repaired = repaired.encode("latin1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            break
    return repaired


# Ikili dosyanin (eski .doc/.xls, zip/xlsx, bozuk yazi tipli PDF) metin diye okunmasi:
# denetim karakterleri ve cozulemeyen karakter (U+FFFD) orani.
BINARY_SAMPLE_CHARS = 3000
BINARY_CHAR_RATIO = 0.05
BINARY_SIGNATURES = ("\ufffd\ufffd\x11\u0871", "\xd0\xcf\x11\xe0", "PK\x03\x04")


def looks_binary(text: str) -> bool:
    """Metin aslinda okunamayan bir dosyanin baytlari mi? (Aralik 2026 taramasinda 13 kayit boyleydi.)"""
    sample = str(text or "")[:BINARY_SAMPLE_CHARS]
    if not sample:
        return False
    if sample.startswith(BINARY_SIGNATURES):
        return True
    # C0 denetim karakterleri (sekme/satir sonu haric), C1 denetim karakterleri (0x80-0x9F) ve U+FFFD:
    # duzgun Turkce/Ingilizce metinde gecmezler.
    bad = sum(
        1 for ch in sample
        if (ord(ch) < 32 and ch not in "\n\r\t\f") or 0x80 <= ord(ch) <= 0x9F or ch == "\ufffd"
    )
    return bad / len(sample) > BINARY_CHAR_RATIO
