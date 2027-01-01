"""Sabah taramasindan sonra: sinav programi ya da mevzuat degistiyse Numan'a sorulacak metni hazirlar.

    python pipeline/degisim_bildir.py duyurular.json yeni-durum.json --onceki degisimler.json --cikti bildirim/

Duyurular kendiliginden canliya gider; sinav tablolari ve mevzuat GITMEZ. Tablo PDF'ten yanlis okunabilir, bir
yonerge maddesi butun cevaplari degistirir. Burada yalniz "degisti" denir, bilgi tabanina hicbir sey yazilmaz.

- Program: core/program_degisimi.py. Eski dosyanin yerine tek bir yeni dosya gelmisse evdeki bilgisayara istek de
  hazirlanir (veri-istek/<ad>, pipeline/veri_istegi.py); belge sunucusu yalniz oradan aciliyor. Gelen veri yine
  ayri dalda durur, PR birlesmeden bot degismez.
- Mevzuat: Ogrenci Isleri'nin mevzuat sayfasi. Listedeki belge kimlikleri ve yanlarindaki metin (senato tarihi)
  onceki taramayla karsilastirilir. Ilk taramada yalniz kaydedilir.

Durum dosyasi (degisimler.json) duyuru-verisi dalinda durur; bir degisiklik bir kez sorulur.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.doc_urls import CONTENT_HOST, document_guid  # noqa: E402
from core.etiketler import document_labels  # noqa: E402
from core.program_degisimi import Change, program_changes  # noqa: E402
from pipeline.veri_guvenlik import UniversitySession  # noqa: E402

LEGISLATION_URL = "https://ogrenciisleri.duzce.edu.tr/sayfa/b149/mevzuat"
SOURCES_FILE = ROOT / "data" / "bolum_kaynaklari.json"
RECORDS_FILE = ROOT / "data" / "knowledge_base.json"
ISTANBUL = ZoneInfo("Europe/Istanbul")
MIN_DOCUMENTS = 10  # bundan azi okunursa sayfa degismis sayilir; "hepsi kaldirildi" diye sorulmaz
MAX_TEXT = 300
TIMEOUT = (10, 20)


def file_url(guid: str) -> str:
    return f"https://{CONTENT_HOST}/file/{guid}"


def parse_legislation(html: str, base: str = LEGISLATION_URL) -> Dict[str, str]:
    """Sayfadaki belgeler: kimlik -> belgenin adi ve satirindaki metin (senato karari, tarih)."""
    found: Dict[str, str] = {}
    for link in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        guid = document_guid(urljoin(base, link["href"]))
        if not guid:
            continue
        # Satir: yalniz bu belgeyi anlatan en genis kutu (li, tr ya da p).
        row = link.find_parent(["li", "tr", "p"])
        guids = {document_guid(urljoin(base, a["href"])) for a in row.find_all("a", href=True)} - {""} if row else set()
        text = " ".join((row if guids == {guid} else link).get_text(" ").split())[:MAX_TEXT]
        if len(text) > len(found.get(guid, "")):
            found[guid] = text
    return found


def legislation_changes(before: Dict[str, str], now: Dict[str, str]) -> List[Tuple[str, str, str]]:
    """(tur, kimlik, metin). before bossa ilk taramadir, degisiklik sayilmaz."""
    if not before:
        return []
    changes = [("yeni", guid, text) for guid, text in now.items() if guid not in before]
    changes += [("metni değişti", guid, text) for guid, text in now.items() if guid in before and before[guid] != text]
    return changes + [("listeden çıktı", guid, text) for guid, text in before.items() if guid not in now]


def already_taken(change: Change, announcements: Dict[str, Any], records: List[Dict]) -> bool:
    """Dosyanin adresi ayniysa: tarama sayfadaki degisikligi gordukten sonra dosya yeniden okunup veriye girmis mi?

    31 Aralik 2026: Makine'nin yeni programi veriye alindi, sonraki tarama ayni yenilemeyi bir daha sordu."""
    if not change.same_file:
        return False
    seen = next(item.get("son_degisme", "") for site in announcements["siteler"] for item in site["duyurular"] if item["adres"] == change.url)
    reads = [record["cekim_tarihi"] for record in records if document_guid(record["url"]) in change.old & set(change.new)]
    return bool(seen and reads) and all(
        datetime.fromisoformat(read).replace(tzinfo=ISTANBUL) >= datetime.fromisoformat(seen) for read in reads
    )


def request_listing(changes: List[Change], text: str) -> Tuple[List[str], str, List[Change]]:
    """Istegin bolumleri, yeni adresli kaynak listesinin metni ve istege girebilen degisiklikler.

    Metinde yalniz eski adres degisir. Dosya yeniden yazilsa bicimi degisir, listeye dokunan her PR ile cakisirdi."""
    listing: Dict[str, Any] = json.loads(text)
    units, included = [], []
    for change in changes:
        sources = listing.get("bolumler", {}).get(change.unit, {}).get("kaynaklar", [])
        old = [source for source in sources if document_guid(source["adres"]) in change.old]
        # Hangi dosyanin hangisinin yerine gectigi belli degilse karar verilmez.
        if len(old) != 1 or len(change.new) != 1:
            continue
        text = text.replace(json.dumps(old[0]["adres"], ensure_ascii=False), json.dumps(file_url(change.new[0])))
        included.append(change)
        units.append(change.unit)
    return list(dict.fromkeys(units)), text, included


def _program_line(change: Change, requested: bool) -> str:
    title = change.title.replace("[", "(").replace("]", ")")
    line = f"- **{change.unit_name}, {change.kind} programı:** [{title}]({change.url}), güncelleme {'.'.join(reversed(change.day.split('-')))}. "
    if change.same_file:
        return line + "Dosyanın adresi aynı ama sayfa yenilenmiş; dosyanın içi değişmiş olabilir."
    if not change.old:
        where = "Dosya Google tablosunda ya da sayfanın kendisinde." if not change.new else "Bot bu programdan gün ve saat söyleyemiyor."
        return line + f"Bu program bizde yok. {where}"
    text = line + "Bölüm başka bir dosya yayımlamış, bizdeki tablo eski olabilir. Bot bunu cevapta söylüyor."
    return text + (" **Yeni dosya bilgisayarından istendi.**" if requested else " Hangi dosyanın geçerli olduğuna elle bakmak gerek.")


def issue_body(programs: List[Change], requested: List[Change], legislation: List[Tuple[str, str, str]], branch: str) -> str:
    known = document_labels().documents
    lines = ["Sabah taraması bunları buldu. Botun verisi değişmedi; sınav tablosu ve mevzuat senin onayınla değişir.", ""]
    if programs:
        lines += ["## Programlar", "", *(_program_line(change, change in requested) for change in programs), ""]
    if legislation:
        lines += [f"## Mevzuat ([sayfa]({LEGISLATION_URL}))", ""]
        for kind, guid, text in legislation:
            ours = "bizde var" if f"belge:{guid}" in known else "bizde yok"
            lines.append(f"- **{kind}:** [{text.replace('[', '(').replace(']', ')') or guid}]({file_url(guid)}) ({ours})")
        lines.append("")
    lines += ["## Ne yapabilirsin", ""]
    if requested:
        name = branch.removeprefix("veri-istek/")
        lines += [
            f"- Hakem penceresi açıksa yeni dosyayı kendiliğinden çeker ve `veri/{name}` dalına koyar.",
            "- Gelen dal denetlenir; sonucu ve PR bağlantısı bu konuya yorum olarak yazılır. Birleştirmezsen hiçbir şey değişmez.",
        ]
    lines += ["- Gerekmeyen bir değişiklikse bu konuyu kapatman yeter; aynısı yeniden sorulmaz."]
    return "\n".join(lines) + "\n"


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("duyurular", type=Path)
    parser.add_argument("durum", type=Path, help="yazilacak durum: bildirilen degisiklikler ve mevzuat listesi")
    parser.add_argument("--onceki", type=Path, help="onceki durum; ayri dosyadir ki soru acilamazsa degisiklik unutulmasin")
    parser.add_argument("--cikti", type=Path, required=True, help="konu.md, baslik.txt ve varsa istek/ buraya yazilir")
    args = parser.parse_args(argv)
    now = datetime.now(ISTANBUL)
    state = {"bildirilen": [], "mevzuat": {}}
    if args.onceki and args.onceki.exists():
        state = json.loads(args.onceki.read_text(encoding="utf-8"))

    announcements = json.loads(args.duyurular.read_text(encoding="utf-8"))
    told = set(state["bildirilen"])
    records = json.loads(RECORDS_FILE.read_text(encoding="utf-8"))
    programs = [
        change for change in program_changes(announcements, document_labels(), now.date())
        if change.key not in told and not already_taken(change, announcements, records)
    ]

    legislation: List[Tuple[str, str, str]] = []
    try:
        session = UniversitySession()
        session.headers.update({"User-Agent": "Mozilla/5.0", "Accept-Language": "tr-TR,tr;q=0.9"})
        requests.packages.urllib3.disable_warnings()
        response = session.get(LEGISLATION_URL, timeout=TIMEOUT, verify=False)
        response.raise_for_status()
        listed = parse_legislation(response.text)
        if len(listed) < MIN_DOCUMENTS:
            raise ValueError(f"yalniz {len(listed)} belge okundu, sayfa degismis olabilir")
        legislation = legislation_changes(state["mevzuat"], listed)
        state["mevzuat"] = listed
        print(f"Mevzuat: {len(listed)} belge, {len(legislation)} degisiklik")
    except (requests.RequestException, ValueError) as exc:
        print(f"::warning::Mevzuat sayfasi okunamadi, sonraki taramada denenir: {type(exc).__name__}: {str(exc)[:200]}")

    write(args.cikti, programs, legislation, now.date())
    state["bildirilen"] = sorted(told | {change.key for change in programs})
    args.durum.write_text(json.dumps(state, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Program: {len(programs)} yeni degisiklik")
    return 0


def write(folder: Path, programs: List[Change], legislation: List[Tuple[str, str, str]], today: date) -> None:
    """Sorulacak bir sey varsa konu metnini, gerekiyorsa bilgisayara birakilacak istegi yazar."""
    count = len(programs) + len(legislation)
    if not count:
        return
    folder.mkdir(parents=True, exist_ok=True)
    units, listing, requested = request_listing(programs, SOURCES_FILE.read_text(encoding="utf-8"))
    branch = f"veri-istek/duyuru-{today:%Y%m%d}"
    if units:
        request = folder / "istek" / "data"
        request.mkdir(parents=True, exist_ok=True)
        (request / "veri_istegi.json").write_text(json.dumps({"bolumler": units}, ensure_ascii=False) + "\n", encoding="utf-8")
        (request / SOURCES_FILE.name).write_text(listing, encoding="utf-8", newline="\n")
        (folder / "dal.txt").write_text(branch, encoding="utf-8")
    (folder / "baslik.txt").write_text(f"{count} değişiklik onayını bekliyor ({today:%d.%m.%Y})", encoding="utf-8")
    (folder / "konu.md").write_text(issue_body(programs, requested, legislation, branch), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
