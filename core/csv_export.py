"""Kayitlari Excel'de acilabilen CSV'ye cevirir; formul enjeksiyonunu onler.

Soruyu herkes yazabilir. Hucre "=HYPERLINK(...)" gibi baslarsa Excel onu formul diye calistirir;
basa konan tek tirnak hucreyi duz metin yapar. Dosya baska ayrac bekleyen bir programda acilirsa
hucre ortadan bolunup yeni bir hucre dogabilir; bu yuzden ayractan sonra gelen isaretler de korunur.
"""

from __future__ import annotations

import csv
import io
import re
from typing import Any, Iterable, Iterator, Mapping, Sequence

# Turkce Excel ayrac olarak noktali virgul bekler; BOM, Turkce harflerin bozulmamasi icindir.
DELIMITER = ";"
BOM = "\ufeff"

_FORMULA_START = re.compile(r"""(^|[,;\t\r\n])([\s"']*)([=+\-@\uff1d\uff0b\uff0d\uff20])""")


def safe_cell(value: Any) -> Any:
    if isinstance(value, (int, float)):
        return value
    text = "\n".join(value) if isinstance(value, (list, tuple)) else str(value)
    return _FORMULA_START.sub(r"\1\2'\3", text)


def csv_lines(rows: Iterable[Mapping[str, Any]], columns: Sequence[str]) -> Iterator[str]:
    """Satir satir uretir; butun kayitlar ayni anda bellege alinmaz (sunucuda 1 GB var)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=DELIMITER, quoting=csv.QUOTE_ALL)
    buffer.write(BOM)
    writer.writerow(columns)
    for row in rows:
        yield buffer.getvalue()
        buffer.seek(0)
        buffer.truncate()
        writer.writerow([safe_cell(row[column]) for column in columns])
    yield buffer.getvalue()
