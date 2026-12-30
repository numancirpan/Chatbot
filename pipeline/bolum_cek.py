"""Secilen bolumlerin belgelerini ceker, etiketler ve veriyi yeniden uretir (data/bolum_kaynaklari.json).

Butun siteyi taramaz ve sayfalardaki baglantilari izlemez: yalniz listedeki adresler alinir, oteki
bolumlerin kayitlari degismez. Universitenin belge sunucusu GitHub'dan ve bulut ortamindan
erisilemedigi icin kendi bilgisayarinda calistirilir. Proje klasorunde, sanal ortam acikken:

    python pipeline/bolum_cek.py makine_muhendisligi            # cek, etiketle, parcala
    python pipeline/bolum_cek.py makine_muhendisligi --push     # ayrica yeni bir dal acip GitHub'a gonder
    python pipeline/bolum_cek.py makine_muhendisligi --ham      # yalniz dosyalarin aslini ayri bir dala gonder
    python pipeline/bolum_cek.py --hepsi --push                 # listedeki butun bolumler tek seferde

- Baslik ve konu listeden gelir: sitede "STAJ" yazan sayfa "Makine Mühendisliği - Staj" olur; model ve
  ogrenci kaynagin hangi bolume ait oldugunu basliktan gorur.
- Listede bir kaynagin adresi degistiyse (main'deki listeye gore, ayni baslik) yeni dosya alininca eskisi veriden ve
  etiketlerden cikar; bot iki tabloyu birden gormez.
- Etiketler (data/belge_etiketleri.json) veriyle AYNI anda eklenir. Etiketsiz belge saklanmadigi icin
  (core/intents.py hidden_for_scope) sonraya birakilsa baska bolumun ogrencisine de gosterilirdi.
- Alinamayan ya da metni okunamayan dosyalar adi ve adresiyle ekrana ve
  data/reports/bolum_<bolum>.md dosyasina yazilir; elle indirilip bakilabilir.
- Kaynaklarin yarisindan azi alinirsa hicbir dosya degismeden durur (ag ya da site sorunu).
- Listedeki "genel" girisi bolum degildir: birden cok bolumun ortak belgeleri. "universite" butun ogrenciler icindir
  (burs, yurt, kutuphane) ve butun duzeyler icin etiketlenir; "isletme_fakultesi" gibi bir fakulte yalniz kendi
  bolumlerinin ogrencisine gorunur. Ortak kural boylece bir kez alinir, bolumlere tek tek kopyalanmaz.
- Yalniz duzce.edu.tr altindaki acik adresler cekilir, robots.txt'ye uyulur (pipeline/veri_guvenlik.py).
- --ham: tablo, Excel ve sema gibi zor dosyalarin okuyucusu gercek dosyayla denenebilsin diye PDF, Word ve
  Excel dosyalarinin asli data/ham/<bolum>/ altinda ayri bir dala konur. O dal main'e birlesmez; bilgi
  tabanina ve parcalara dokunulmaz.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.etiketler import document_key, label_key, read_labels_file  # noqa: E402
from pipeline.tablolari_yenile import preflight  # noqa: E402
from pipeline.veri_guvenlik import UniversitySession, check_departments  # noqa: E402

KB = ROOT / "data" / "knowledge_base.json"
CHUNKS = ROOT / "data" / "chunks.json"
LABELS = ROOT / "data" / "belge_etiketleri.json"
SOURCES = ROOT / "data" / "bolum_kaynaklari.json"
REPORTS = ROOT / "data" / "reports"
RAW = ROOT / "data" / "ham"
# Bundan kisa metin suphelidir: taranmis resim, bos form ya da yalniz menu.
MIN_TEXT = 200
MIN_FETCHED_RATIO = 0.5
MAX_RAW_BYTES = 15_000_000
CATEGORY, GENERAL_CATEGORY = "fakulte_bolum", "merkezi_mevzuat"
ALL_LEVELS = ["on_lisans", "lisans", "lisansustu"]
UNIVERSITY = "universite"

NOT_CHUNKED = 3  # cikis kodu: belgeler alindi ve kaydedildi, parcalar yenilenemedi

Problem = Tuple[Dict, str]


def load_departments() -> Dict[str, Dict]:
    return json.loads(SOURCES.read_text(encoding="utf-8"))["bolumler"]


def load_general() -> Dict[str, Dict]:
    """Universitenin ve fakultelerin ortak kaynaklari: birim -> kaynaklar. Bolum listesinden ayri durur, bot bunlari
    bolum sanmaz."""
    return json.loads(SOURCES.read_text(encoding="utf-8")).get("genel", {})


def make_crawler():
    from pipeline.crawler import AdvancedUniversityCrawler

    crawler = AdvancedUniversityCrawler()
    headers = crawler.session.headers
    crawler.session = UniversitySession()
    crawler.session.headers.update(headers)
    return crawler


def fetch(sources: List[Dict], crawler, category: str = CATEGORY) -> Tuple[List[Dict], List[Problem]]:
    """Listedeki adresleri ceker. Donus: (kayitlar, sorunlular); az metinli kayit iki listede de yer alir."""
    crawler.full_tables = True
    records, problems = [], []
    for source in sources:
        if source.get("bekliyor"):  # metni guvenle okunamiyor; asli --ham ile alinana kadar veriye girmez
            problems.append((source, f"bekliyor: {source['bekliyor']}"))
            continue
        if source.get("elle"):  # metni gozle okunup veriye kondu; okuyucu ayni dosyayi yanlis okur, ustune yazmasin
            problems.append((source, f"yeniden çekilmedi, elle okundu: {source['elle']}"))
            continue
        url = source["adres"]
        crawler.side_names = tuple(source.get("yan_yana", ()))
        try:
            record = crawler.process_url(url, category)
        except Exception as error:  # tek bozuk dosya butun bolumu dusurmesin; raporda adiyla gorunur
            problems.append((source, f"okunurken hata: {type(error).__name__}: {error}"))
            continue
        if not record:
            problems.append((source, crawler.fetch_errors.get(url) or "alinamadi"))
            continue
        record["baslik"] = source["baslik"]
        records.append(record)
        length = len(record["icerik"].strip())
        if length < MIN_TEXT:
            problems.append((source, f"az metin: {length} karakter, taranmis resim ya da bos form olabilir"))
    return records, problems


def merge_records(existing: List[Dict], fetched: List[Dict]) -> List[Dict]:
    """Yeni kayitlar sona eklenir; ayni belgenin eski kaydi cikar, obur kayitlara dokunulmaz.

    Anahtar "#bolum"u da tasir (label_key): belgeye dayanan derleme, belge yeniden cekilince silinmez."""
    keys = {label_key(record["url"]) for record in fetched}
    return [record for record in existing if label_key(record.get("url", "")) not in keys] + fetched


def add_labels(sources: List[Dict], unit: str, path: Path = LABELS, general: bool = False, reason: str = "") -> int:
    """Etiketi olmayan kaynaklari dosyanin sonuna, var olan satir bicimiyle ekler. Donus: eklenen sayisi.

    general: "genel" listesinden gelen birim; universite butun duzeyler, fakulte yalniz lisans icindir."""
    data = read_labels_file(str(path))
    known = {document_key(url) for item in data["belgeler"] for url in [item["adres"], *item.get("kopyalar", [])]}
    if unit not in data["birimler"]:
        raise ValueError(f"{unit}: {path.name} birimleri arasinda yok; once birim eklenir")
    owner = "bölümün" if not general else "üniversitenin" if unit == UNIVERSITY else "fakültenin"
    levels = ALL_LEVELS if general and unit == UNIVERSITY else ["lisans"]
    reason = reason or f"{owner} kendi sitesi (data/bolum_kaynaklari.json)"
    lines = []
    for source in sources:
        if document_key(source["adres"]) in known:
            continue
        label = {"adres": source["adres"], "baslik": source["baslik"], "duzey": levels, "birim": [unit],
                 "konu": source["konu"], "dayanak": reason}
        lines.append("    " + json.dumps(label, ensure_ascii=False))
    if not lines:
        return 0
    head, separator, tail = path.read_text(encoding="utf-8").rpartition("\n  ]")
    if not separator:
        raise ValueError(f"{path}: 'belgeler' listesinin sonu bulunamadi")
    path.write_text(head + ",\n" + ",\n".join(lines) + separator + tail, encoding="utf-8", newline="\n")
    return len(lines)


def committed_sources() -> List[Dict]:
    """main'deki (calisma klasorunun ciktigi commit'teki) listenin butun kaynaklari; okunamazsa bos."""
    done = subprocess.run(["git", "show", f"HEAD:{SOURCES.relative_to(ROOT).as_posix()}"], cwd=ROOT, capture_output=True)
    if done.returncode:
        return []
    data = json.loads(done.stdout.decode("utf-8"))
    return [source for unit in [*data["bolumler"].values(), *data.get("genel", {}).values()] for source in unit["kaynaklar"]]


def replaced_documents(before: List[Dict], sources: List[Dict], listed: List[Dict]) -> Dict[str, str]:
    """Yeni belge -> yerine gectigi eski belge. Ayni baslikta tek eski varsa ve eski adres listede hic kalmadiysa."""
    now, old = {document_key(source["adres"]) for source in listed}, {}
    for source in before:
        key = document_key(source["adres"])
        if key not in now:
            old.setdefault(source["baslik"], set()).add(key)
    known = {document_key(source["adres"]) for source in before}
    return {
        document_key(source["adres"]): next(iter(old[source["baslik"]]))
        for source in sources
        if document_key(source["adres"]) not in known and len(old.get(source["baslik"], ())) == 1
    }


def remove_labels(keys: set, path: Path = LABELS) -> int:
    """Veriden cikan belgelerin etiket satirlarini siler; obur satirlarin bicimine dokunmaz. Donus: silinen sayisi."""
    kept, removed = [], 0
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.startswith('    {"adres": '):
            item = json.loads(line.rstrip(","))
            if not item.get("kopyalar") and label_key(item["adres"]) in keys:
                removed += 1
                continue
        elif line.startswith("  ]") and removed:
            kept[-1] = kept[-1].rstrip(",")  # son satir silindiyse
        kept.append(line)
    if removed:
        path.write_text("\n".join(kept), encoding="utf-8", newline="\n")
    return removed


def rebuild_chunks() -> bool:
    """Parcalari yeniden uretir ve tekrarlari ayiklar. Biri bozulursa eski parcalar geri konur, yarim veri kalmaz.

    Cikti kodlamasi acikca verilir: Windows'ta cikti dosyaya giderken harfler cp1254'e cevriliyor, ayiklama raporundaki
    bir isaret (\\uf0b7) islemi durduruyordu. 30 Aralik'ta uc cekimin ucu de 500-750 fazla parcayla geldi."""
    before = CHUNKS.read_bytes()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8:replace"}
    for script in (["pipeline/smart_chunker.py"], ["pipeline/noise_audit.py", "--apply"]):
        if subprocess.run([sys.executable, *script], cwd=ROOT, env=env).returncode:
            CHUNKS.write_bytes(before)
            return False
    return True


def report_markdown(unit: str, sources: List[Dict], records: List[Dict], problems: List[Problem]) -> str:
    lines = [f"# Bölüm verisi: {unit}", "", f"Tarih: {datetime.now():%Y-%m-%d %H:%M}", "",
             f"Listede {len(sources)} kaynak, alınan {len(records)}, bakılması gereken {len(problems)}.", "",
             "## Okunamayan ya da az metin veren kaynaklar", ""]
    lines += [f"- {source['baslik']}: {source['adres']} ({reason})" for source, reason in problems] or ["- Yok"]
    lines += ["", "## Alınan kaynaklar", "", "| Başlık | Tür | Karakter | Adres |", "|---|---|---|---|"]
    lines += [f"| {r['baslik']} | {r.get('icerik_tipi', '')} | {len(r['icerik'])} | {r['url']} |" for r in records]
    return "\n".join(lines) + "\n"


def push(units: List[str], reports: List[Path]) -> None:
    name = units[0].replace("_", "-") if len(units) == 1 else "toplu"
    branch = f"veri/bolum-{name}-{datetime.now():%Y%m%d-%H%M}"
    for command in (
        ["git", "checkout", "-b", branch],
        ["git", "add", *(str(path) for path in (KB, CHUNKS, LABELS, *reports))],
        ["git", "commit", "-m", f"Veri: {', '.join(units)} belgeleri ve etiketleri"],
        ["git", "push", "-u", "origin", branch],
    ):
        subprocess.run(command, cwd=ROOT, check=True)
    print(f"\n{branch} dali gonderildi.")


def raw_type(content: bytes) -> str:
    """Dosyanin turu ilk baytlarindan: adreslerde uzanti yok."""
    if content[:4] == b"%PDF":
        return "pdf"
    if content[:4] == b"\xd0\xcf\x11\xe0":
        return "ole"  # eski .doc/.xls
    if content[:2] == b"PK":
        return "xlsx" if b"xl/workbook" in content else "pptx" if b"ppt/slides/" in content else "docx"
    if content[:3] == b"\xff\xd8\xff":
        return "jpg"
    if content[:4] == b"\x89PNG":
        return "png"
    return "bin"


def save_raw(sources: List[Dict], crawler, folder: Path) -> Tuple[List[Dict], List[Problem]]:
    """Listedeki belgelerin (sayfalar haric) aslini kaydeder; liste.json hangi dosyanin hangi kaynak oldugunu yazar."""
    folder.mkdir(parents=True, exist_ok=True)
    saved, problems = [], []
    # Okunmayi bekleyen belge varsa yalniz onlar indirilir: gerisinin metni zaten veride.
    sources = [source for source in sources if source.get("bekliyor")] or sources
    for source in sources:
        url = source["adres"]
        if not crawler.is_document_url(url):
            continue
        try:
            response = crawler._get(url, timeout=30)
            response.raise_for_status()
        except Exception as error:
            problems.append((source, f"{type(error).__name__}: {error}"))
            continue
        content = response.content
        if len(content) > MAX_RAW_BYTES:
            problems.append((source, f"cok buyuk: {len(content) // 1_000_000} MB"))
            continue
        name = f"{url.rstrip('/').rsplit('/', 1)[-1]}.{raw_type(content)}"
        (folder / name).write_bytes(content)
        saved.append({"adres": url, "baslik": source["baslik"], "dosya": name, "bayt": len(content)})
        print(f"  {name}  {source['baslik']}")
    (folder / "liste.json").write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8", newline="\n")
    return saved, problems


def push_raw(unit: str, folder: Path) -> None:
    """Asil dosyalar icin ayri dal; ardindan main'e donulur ki sonraki komutlar main'den baslasin."""
    branch = f"ham/{unit.replace('_', '-')}-{datetime.now():%Y%m%d-%H%M}"
    for command in (
        ["git", "checkout", "-b", branch],
        ["git", "add", str(folder)],
        ["git", "commit", "-q", "-m", f"Asil dosyalar: {unit} (main'e birlesmez)"],
        ["git", "push", "-u", "origin", branch],
        ["git", "checkout", "main"],
    ):
        subprocess.run(command, cwd=ROOT, check=True)
    print(f"\n{branch} dali gonderildi.")


def main(argv: List[str] | None = None) -> int:
    general = load_general()
    departments = {**load_departments(), **general}
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bolum", nargs="*", help=f"bolum adlari: {', '.join(sorted(departments))}")
    parser.add_argument("--hepsi", action="store_true", help="listedeki butun bolumler")
    parser.add_argument("--push", action="store_true", help="yeni bir veri dali acip GitHub'a gonder")
    parser.add_argument("--ham", action="store_true", help="yalniz dosyalarin aslini ayri bir dala gonder")
    args = parser.parse_args(argv)
    units = sorted(departments) if args.hepsi else list(dict.fromkeys(args.bolum))
    unknown = [unit for unit in units if unit not in departments]
    if unknown or not units:
        parser.error(f"listede olmayan bolum: {', '.join(unknown)}" if unknown else "bolum adi ya da --hepsi yaz")
    for stream in (sys.stdout, sys.stderr):  # Windows konsolu Turkce karakterde hata vermesin
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    invalid = check_departments({unit: departments[unit] for unit in units})
    if invalid:
        print("DURDU: kaynak listesinde sorun var, hicbir sey cekilmedi.\n  " + "\n  ".join(invalid[:20]))
        return 2
    if args.push:
        problem = preflight()
        if problem:
            print(problem)
            return 2
    if args.ham:
        codes = [download_raw(unit, departments[unit]["kaynaklar"]) for unit in units]
        return max(codes)

    crawler, taken, skipped = make_crawler(), {}, []
    for unit in units:
        records = fetch_department(unit, departments[unit]["kaynaklar"], crawler,
                                   GENERAL_CATEGORY if unit == UNIVERSITY else CATEGORY)
        if records is None:
            skipped.append(unit)
        else:
            taken[unit] = records
    if not taken:
        print("\nDURDU: hicbir dosya degismedi. Internet baglantisini ve bolum sitesinin acildigini kontrol edip yeniden dene.")
        return 2

    existing = json.loads(KB.read_text(encoding="utf-8"))
    for records, _ in taken.values():
        existing = merge_records(existing, records)
    keys = {unit: {document_key(record["url"]) for record in records} for unit, (records, _) in taken.items()}
    listed = [source for unit in departments.values() for source in unit["kaynaklar"]]
    replaced = replaced_documents(committed_sources(), [s for unit in taken for s in departments[unit]["kaynaklar"]], listed)
    gone = {old for new, old in replaced.items() if any(new in fetched for fetched in keys.values())}
    existing = [record for record in existing if label_key(record.get("url", "")) not in gone]
    KB.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    added = sum(
        add_labels([s for s in departments[unit]["kaynaklar"] if document_key(s["adres"]) in keys[unit]], unit, LABELS,
                   general=unit in general)
        for unit in taken
    )
    if gone:
        print(f"{remove_labels(gone)} eski belge yerine yenisi geldigi icin cikti.")
    chunked = rebuild_chunks()

    REPORTS.mkdir(exist_ok=True)
    chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
    reports = []
    print(f"\n{added} belge etiketlendi, toplam parca: {len(chunks)}")
    for unit, (records, problems) in taken.items():
        report = REPORTS / f"bolum_{unit}.md"
        report.write_text(report_markdown(unit, departments[unit]["kaynaklar"], records, problems), encoding="utf-8", newline="\n")
        reports.append(report)
        own = sum(1 for chunk in chunks if document_key(chunk["source_url"]) in keys[unit])
        print(f"  {unit}: {len(records)}/{len(departments[unit]['kaynaklar'])} kaynak, {own} parca. Rapor: {report}")
    if skipped:
        print(f"  CEKILEMEDI (verisi degismedi): {', '.join(skipped)}")
    if not chunked:
        print("UYARI: parcalar yenilenemedi, data/chunks.json eski olabilir. Belgeler kaydedildi.")
        return NOT_CHUNKED
    if args.push:
        push(list(taken), reports)
    return 0


def fetch_department(unit: str, sources: List[Dict], crawler, category: str = CATEGORY) -> Tuple[List[Dict], List[Problem]] | None:
    """Bir bolumun kaynaklari; yarisindan azi alindiysa None (o bolumun verisi degismez)."""
    print(f"\n{unit}: {len(sources)} kaynak cekiliyor...")
    records, problems = fetch(sources, crawler, category)
    print(f"Alinan: {len(records)}/{len(sources)}")
    if problems:
        print("Okunamayan ya da az metin veren kaynaklar (elle indirip bakabilirsin):")
        for source, reason in problems:
            print(f"  - {source['baslik']}\n    {source['adres']}\n    neden: {reason[:200]}")
    readable = sum(1 for source in sources if not (source.get("bekliyor") or source.get("elle")))
    if not records or len(records) < readable * MIN_FETCHED_RATIO:
        print("Kaynaklarin yarisindan azi alindi, bu bolumun verisi degismeyecek.")
        return None
    return records, problems


def download_raw(unit: str, sources: List[Dict]) -> int:
    print(f"{unit}: dosyalarin asli indiriliyor...")
    folder = RAW / unit
    saved, problems = save_raw(sources, make_crawler(), folder)
    for source, reason in problems:
        print(f"  ALINAMADI: {source['baslik']}\n    {source['adres']}\n    neden: {reason[:200]}")
    if not saved:
        print("\nDURDU: hic dosya alinamadi. Internet baglantisini kontrol edip yeniden dene.")
        return 2
    print(f"\n{len(saved)} dosya, {sum(item['bayt'] for item in saved) / 1_000_000:.1f} MB")
    push_raw(unit, folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
