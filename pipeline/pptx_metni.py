"""PowerPoint (.pptx) sunumunun metni. Dosya bir zip'tir; ek kutuphane gerekmez."""

import io
import re
import zipfile
from xml.etree import ElementTree

_TEXT = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_SLIDE = re.compile(r"ppt/slides/slide(\d+)\.xml")


def is_pptx(content: bytes) -> bool:
    return content[:2] == b"PK" and b"ppt/slides/" in content


def pptx_text(content: bytes) -> str:
    """Slaytlar sirayla, her paragraf bir satir; slaytlarin arasi bos satir. Resim icindeki yazi okunmaz."""
    slides = []
    with zipfile.ZipFile(io.BytesIO(content)) as file:
        names = [(int(match.group(1)), match.group(0)) for match in map(_SLIDE.fullmatch, file.namelist()) if match]
        for _, name in sorted(names):
            root = ElementTree.fromstring(file.read(name))
            lines = [" ".join("".join(run.text or "" for run in p.iter(f"{_TEXT}t")).split()) for p in root.iter(f"{_TEXT}p")]
            slides.append("\n".join(line for line in lines if line))
    return "\n\n".join(slide for slide in slides if slide)
