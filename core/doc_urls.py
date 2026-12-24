"""Universitenin belge (PDF/DOCX) adresleri: eski ve yeni adresi ayni belge olarak tanimak.

Aralik 2026'da belgeler cdn.duzce.edu.tr/File/GetFile/<kimlik> adresinden
content.duzce.edu.tr/file/<kimlik> adresine tasindi; kimlik (GUID) ayni kaldi. Ornek:
  eski: https://cdn.duzce.edu.tr/File/GetFile/e61c395b-bd05-4300-b312-0753ab748943
  yeni: https://content.duzce.edu.tr/file/e61c395b-bd05-4300-b312-0753ab748943
Eski adres artik acilmiyor. Bu modul:
  - document_guid: adresteki belge kimligini bulur (cdn, content ve panel adresleri),
  - current_document_url: eski cdn adresini yeni content adresine cevirir (#bolum kismi kalir),
  - source_key: iki adres ayni belgeyi (ve ayni #bolumu) gosteriyorsa ayni anahtari verir.
Golden ve heldout setlerindeki adresler degistirilmez; karsilastirma bu anahtarla yapilir.
"""

from __future__ import annotations

import re
from urllib.parse import urldefrag, urlparse

OLD_CDN_HOST = "cdn.duzce.edu.tr"
CONTENT_HOST = "content.duzce.edu.tr"
DOCUMENT_HOSTS = {OLD_CDN_HOST, CONTENT_HOST, "panel.duzce.edu.tr"}
GUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
# /File/GetFile/<kimlik> (cdn), /Dosya/GetFile/<kimlik> (panel), /file/<kimlik> (content)
DOCUMENT_PATH = re.compile(rf"/+(?:file/getfile|dosya/getfile|file)/({GUID})/?$", re.IGNORECASE)


def document_guid(url: str) -> str:
    """Belge adresindeki kimlik (kucuk harf); belge adresi degilse bos."""
    base, _ = urldefrag(str(url or "").strip())
    parsed = urlparse(base)
    if parsed.netloc.lower() not in DOCUMENT_HOSTS:
        return ""
    match = DOCUMENT_PATH.search(parsed.path)
    return match.group(1).lower() if match else ""


def is_document_path(url: str) -> bool:
    """content.duzce.edu.tr/file/<kimlik> gibi uzantisiz belge adreslerini de tanir."""
    return bool(DOCUMENT_PATH.search(urlparse(urldefrag(str(url or ""))[0]).path))


def current_document_url(url: str) -> str:
    """Eski cdn belge adresini yeni content adresine cevirir; diger adresler aynen doner."""
    text = str(url or "").strip()
    base, fragment = urldefrag(text)
    if urlparse(base).netloc.lower() != OLD_CDN_HOST:
        return text
    guid = document_guid(base)
    if not guid:
        return text
    new = f"https://{CONTENT_HOST}/file/{guid}"
    return f"{new}#{fragment}" if fragment else new


def source_key(url: str) -> str:
    """Iki adres ayni kaynagi gosteriyorsa ayni anahtar: belge kimligi (+ #bolum) ya da adresin kendisi."""
    text = str(url or "").strip()
    base, fragment = urldefrag(text)
    guid = document_guid(base)
    if guid:
        return f"belge:{guid}" + (f"#{fragment.lower()}" if fragment else "")
    return text.rstrip("/").lower()
