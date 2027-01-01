"""Kaynak karsilastirmasinin (pipeline/kaynak_karsilastir.py) sonucunu ozetler, sorar ve yeni veriyi hazirlar.

    python pipeline/kaynak_bildir.py yapildi kaynaklar.json                       # bu turda okunduysa 0
    python pipeline/kaynak_bildir.py bildir sayfa.json --dosyalar dal/ --onceki kaynaklar.json \\
        --durum yeni.json --ozet kaynak-ozeti.md --cikti bildirim/ --acik 163,171

- Ozet her calismada yazilir: kac kaynak karsilastirildi, kaci degisti, kaci acilamadi. Acilamayan "ayni" sayilmaz.
- Bir fark bir kez sorulur (GitHub konusu). Bot kendiliginden degismez: yeni metin veri/kaynak-<tarih> dalina konur,
  Numan PR'i birlestirirse canliya gider. Konuyu kapatirsa o fark bir daha sorulmaz ve dala konmaz.
- Dal her zaman o gun bekleyen farklarin hepsini tasir; ust uste gelen farklarda yalniz sonuncusunu birlestirmek yeter.
- Yeni metin eskisinden cok kisaysa, kayit elle yazilmis bir ozetse ya da kaynak kalkmissa veri hazirlanmaz, yalniz
  haber verilir: neyin yazilacagina insan karar verir.
- Dosyalarin sonucu bilgisayardaki bekciden gelir (kaynak-dosya dali, pipeline/dosya_karsilastir.py).
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.etiketler import document_key  # noqa: E402
from core.text import normalize_text  # noqa: E402
from pipeline.google_tablo import plain_csv, with_read_date  # noqa: E402
from pipeline.sabah_istegi import read_this_round  # noqa: E402
from pipeline.kaynak_karsilastir import CHANGED, FORMAT, MISSING, SAME, UNREAD, Change, Source, judge, load_sources  # noqa: E402

KB, CHUNKS, SUPPLEMENTAL = (ROOT / "data" / f"{name}.json" for name in ("knowledge_base", "chunks", "supplemental_sources"))
REVIEWED = ROOT / "data" / "incelenen_dosyalar.json"
# Google tablolarinin satir satir testleri: tablonun kimligi -> test dosyasi
SHEET_TESTS = {
    "1oiPS4DQhZK3_b0IFFvKhqp9AIksoXYSr": ROOT / "tests" / "veri" / "bilgisayar-final.csv",
    "1Utx4RX0ASYSbXsZgr2-japo-ngK1CdqyVQhqniFn72U": ROOT / "tests" / "veri" / "eem-final.csv",
}
ISTANBUL = ZoneInfo("Europe/Istanbul")
FILE_RESULTS = ("dosya.json", "program.json")  # haftalik, gunluk; ayni dosyada yeni olan gecerli
MANY_UNREAD = 0.5  # sayfalarin bundan fazlasi acilmadiysa sorun bu makinededir, gun sayilmaz
UNREAD_DAYS = 3
STALE_DAYS = 10
MIN_KEPT = 0.4  # yeni metin eskisinin bu kadarindan kisaysa sayfa bosalmis olabilir
MAX_CHANGES, MAX_LISTED, CONTEXT_WORDS, MAX_WORDS = 3, 25, 8, 40
EMPTY_STATE: Dict[str, Any] = {"surum": 1, "okuma": "", "sorulan": {}, "izler": {}, "baglantilar": {}, "acilamayan": {}, "sayim": {},
                               "belge_konulari": []}


class Finding(NamedTuple):
    source: Source
    state: str
    trace: str  # yeni halin kimligi; ayni kimlik ikinci kez sorulmaz
    changes: List[Change]
    text: str = ""  # doluysa veri hazirlanabilir
    note: str = ""
    sheet: str = ""


def _trace(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]


# --- farklari topla ---

def merge_files(folder: Path | None) -> Tuple[Dict[str, Dict], Dict[str, str]]:
    """Bilgisayardan gelen dosya sonuclari ve hangi kapsamin en son ne zaman okundugu."""
    results: Dict[str, Dict] = {}
    read: Dict[str, str] = {}
    parts = []
    for name in FILE_RESULTS:
        path = folder / name if folder else None
        if path and path.exists():
            parts.append(json.loads(path.read_text(encoding="utf-8")))
    for part in sorted(parts, key=lambda part: part["okuma"]):
        results.update(part["sonuc"])
        read[part["kapsam"]] = part["okuma"]
    return results, read


def reviewed_files() -> Dict[str, str]:
    """Farki yalniz okuma bicimi olan, elle bakilmis dosyalar: adres -> dosyanin izi."""
    return {item["adres"]: item["iz"] for item in json.loads(REVIEWED.read_text(encoding="utf-8"))["dosyalar"]}


def resolve(source: Source, result: Dict, reviewed: Dict[str, str]) -> Dict:
    """Dosya sonucu gunler once gelmis olabilir: arada veri yenilendiyse fark kalmamistir. Elle bakilmis dosya, izi
    degismedikce aynidir."""
    if source.kind != "dosya" or "metin" not in result:
        return result
    if result.get("iz") and reviewed.get(source.url) == result["iz"]:
        return {"durum": SAME, "iz": result["iz"]}
    state, changes = judge(source.record["icerik"], result["metin"])
    return {**result, "durum": state, "fark": changes}


def find(sources: List[Source], results: Dict[str, Dict], state: Dict[str, Any]) -> List[Finding]:
    """Bugun duran butun farklar; daha once sorulmus olanlar da icindedir."""
    found = []
    for source in sources:
        result = results.get(source.url)
        if not result:
            continue
        if result["durum"] == CHANGED:
            found.append(_changed(source, result))
        elif result["durum"] == MISSING:
            found.append(Finding(source, MISSING, MISSING, [], note=f"{result['neden']}. Bot hâlâ eski metni kullanıyor."))
        elif source.summary and result.get("iz") and _previous(source, state) not in ("", result["iz"]):
            # Sayfanin izi onceki metnidir, dosyaninki yalniz kimligi: sayfada neyin degistigi de yazilabilir.
            changes = judge(_previous(source, state), result["iz"])[1] if source.kind == "sayfa" else []
            if changes or source.kind != "sayfa":
                note = "Kaynak değişmiş. Bizdeki metin elle düzenlendiği için kendiliğinden yenilenmez, elle bakmak gerek."
                found.append(Finding(source, CHANGED, _trace(result["iz"]), changes, note=note))
        elif result["durum"] == UNREAD and len(state["acilamayan"].get(source.url, [])) >= UNREAD_DAYS:
            found.append(Finding(source, UNREAD, UNREAD, [], note=f"{UNREAD_DAYS} gündür açılamıyor: {result['neden']}."))
    return found


def _previous(source: Source, state: Dict[str, Any]) -> str:
    """Elle duzenlenen kaydin kaynaginin onceki okumasi; ilk okumada ya da kayit o gunden beri yenilendiyse bos."""
    before = state["izler"].get(source.url)
    return before["iz"] if before and before["kayit"] == _trace(source.record["icerik"]) else ""


def _changed(source: Source, result: Dict) -> Finding:
    if not result.get("metin"):
        return Finding(source, CHANGED, _trace(result["neden"]), [], note=f"Kendiliğinden okunamadı: {result['neden']}. Elle bakmak gerek.")
    text, changes = result["metin"], [tuple(change) for change in result["fark"]]
    if len(text) < MIN_KEPT * len(source.record["icerik"]):
        return Finding(source, CHANGED, _trace(text), changes, note="Yeni metin eskisinden çok kısa; sayfa boşalmış olabilir. Elle bakmak gerek.")
    return Finding(source, CHANGED, _trace(text), changes, text, sheet=result.get("tablo", ""))


def link_changes(sources: List[Source], results: Dict[str, Dict], before: Dict[str, Dict[str, str]]) -> List[Tuple[Source, List[str], List[str]]]:
    """(sayfa, cikan belgeler, gelen belgeler). Sayfa ilk kez okunuyorsa degisiklik sayilmaz."""
    changed = []
    for source in sources:
        links, old = results.get(source.url, {}).get("baglantilar"), before.get(source.url)
        if links is None or old is None:
            continue
        gone = [old[guid] or guid for guid in old if guid not in links]
        new = [links[guid] or guid for guid in links if guid not in old]
        if gone or new:
            changed.append((source, gone, new))
    return changed


# --- yazi ---

def plain(text: str) -> str:
    """Siteden gelen metin konuda baglanti, etiket ya da bicim olmasin."""
    return re.sub(r"([\\`*_\[\]<>#|~])", r"\\\1", " ".join(text.split())).replace("@", "@\u200b").replace("://", ":\u200b//")


def side_by_side(old: str, new: str) -> Tuple[str, str]:
    """Iki blogun yalniz degisen yeri, cevresindeki birkac kelimeyle; degisen kelimeler kalin."""
    if not old or not new:
        words = (old or new).split()
        short = plain(" ".join(words[:MAX_WORDS])) + (" ..." if len(words) > MAX_WORDS else "")
        return (short, "") if old else ("", short)
    before, after = old.split(), new.split()
    opcodes = [op for op in difflib.SequenceMatcher(None, [normalize_text(w) for w in before], [normalize_text(w) for w in after], autojunk=False).get_opcodes()]
    real = [op for op in opcodes if op[0] != "equal"]
    if not real:
        return plain(old[:200]), plain(new[:200])

    def show(words: List[str], start: int, end: int) -> str:
        first, last = max(0, real[0][start] - CONTEXT_WORDS), min(len(words), real[-1][end] + CONTEXT_WORDS)
        parts = []
        for op in opcodes:
            piece = words[max(first, op[start]):min(last, op[end])]
            if piece and op[0] == "equal":
                parts.append(plain(" ".join(piece if len(piece) <= 2 * CONTEXT_WORDS else [*piece[:CONTEXT_WORDS], "...", *piece[-CONTEXT_WORDS:]])))
            elif piece:
                parts.append(f"**{plain(' '.join(piece[:MAX_WORDS]))}**" + (" ..." if len(piece) > MAX_WORDS else ""))
        return ("... " if first else "") + " ".join(parts) + (" ..." if last < len(words) else "")

    return show(before, 1, 2), show(after, 3, 4)


def _finding_lines(finding: Finding) -> List[str]:
    kind = {"dosya": "dosya", "tablo": "Google tablosu"}.get(finding.source.kind, "sayfa")
    lines = [f"- **{plain(finding.source.title)}** ([{kind}]({finding.source.url}))" + (f": {finding.note}" if finding.note else "")]
    for old, new in finding.changes[:MAX_CHANGES]:
        before, after = side_by_side(old, new)
        if before and after:
            lines += [f"  - {'Önceden' if finding.source.summary else 'Bizde'}: {before}", f"  - Şimdi: {after}"]
        else:
            lines.append(f"  - Kaynaktan kalkmış: {before}" if before else f"  - Yeni eklenmiş: {after}")
    if len(finding.changes) > MAX_CHANGES:
        lines.append(f"  - ve {len(finding.changes) - MAX_CHANGES} fark daha")
    return lines


def issue_body(new: List[Finding], links: List[Tuple[Source, List[str], List[str]]], waiting: int, branch: str, repo: str) -> str:
    """branch bossa hazir veri yoktur."""
    lines = ["Botun elindeki kaynaklar bugünkü halleriyle karşılaştırıldı ve bunlar farklı çıktı. Botun verisi değişmedi.", ""]
    for heading, state in (("Değişenler", CHANGED), ("Kaldırılanlar", MISSING), ("Açılamayanlar", UNREAD)):
        part = [finding for finding in new if finding.state == state]
        if part:
            lines += [f"## {heading}", ""]
            lines += [line for finding in part[:MAX_LISTED] for line in _finding_lines(finding)]
            lines += [f"- ve {len(part) - MAX_LISTED} kaynak daha (özette)"] if len(part) > MAX_LISTED else []
            lines.append("")
    if links:
        lines += ["## Sayfalardaki belgeler", ""]
        for source, gone, added in links[:MAX_LISTED]:
            parts = [f"{label}: {', '.join(plain(title) for title in titles[:5])}" for label, titles in (("çıkan", gone), ("gelen", added)) if titles]
            lines.append(f"- **{plain(source.title)}** ([sayfa]({source.url})) {'; '.join(parts)}")
        lines += ["", "Gelen belge bizde yok; eklenmesini istersen proje sohbetine yaz.", ""]
    lines += ["## Ne yapabilirsin", ""]
    if branch:
        lines += [
            f"- **Doğruysa:** [yeni metinleri taşıyan PR'ı aç](https://github.com/{repo}/compare/main...{branch}?expand=1) ve testler yeşil olunca birleştir. "
            f"Dal: `{branch}`" + (f"; daha önce sorulup bekleyen {waiting} fark da içinde." if waiting else "."),
        ]
    elif any(finding.text for finding in new):
        lines.append("- Yeni metinler kendiliğinden hazırlanamadı; proje sohbetine yaz, elle hazırlansın.")
    return "\n".join([*lines, "- **Gerekmiyorsa:** bu konuyu kapat. Botun metni aynı kalır, aynı fark bir daha sorulmaz.", ""])


def summary_text(now: datetime, sources: List[Source], results: Dict[str, Dict], found: List[Finding], new: List[Finding],
                 read: Dict[str, str], state: Dict[str, Any]) -> str:
    counts = state["sayim"]
    by_hand = [source for source in sources if source.kind == "elle"]
    unread = [(source, results[source.url]["neden"]) for source in sources if results.get(source.url, {}).get("durum") == UNREAD]
    lines = [
        "# Kaynak karşılaştırması", "", f"Son okuma: {now:%d.%m.%Y %H:%M}", "",
        f"**{counts['karsilastirilan']} kaynak karşılaştırıldı: {counts['ayni']} aynı, {counts['degisen']} değişmiş, "
        f"{counts['kalkmis']} kaldırılmış, {counts['acilamayan']} açılamadı.**", "",
        f"- Botun kullandığı kaynak: {counts['toplam']}",
        f"- Henüz karşılaştırılmayan dosya: {counts['bekleyen']}" + ("" if read else " (bilgisayardaki hakem penceresi açılınca okunur)"),
        f"- Kendiliğinden okunamayan, elle bakılan: {len(by_hand)}",
        f"- Yeni sorulan fark: {len(new)}",
    ]
    for scope, label in (("program", "Sınav ve ders programı dosyaları"), ("dosya", "Bütün dosyalar")):
        if scope in read:
            days = (now.date() - datetime.fromisoformat(read[scope]).astimezone(ISTANBUL).date()).days
            late = " **Hakem penceresi uzun süredir açılmamış.**" if scope == "dosya" and days > STALE_DAYS else ""
            lines.append(f"- {label}: en son {days} gün önce okundu.{late}" if days else f"- {label}: bugün okundu.")
    lines.append("")
    sections = [
        ("Değişenler", [f for f in found if f.state == CHANGED]), ("Kaldırılanlar", [f for f in found if f.state == MISSING]),
    ]
    for heading, part in sections:
        if part:
            lines += [f"## {heading}", "", *(line for finding in part for line in _finding_lines(finding)), ""]
    if unread:
        lines += ["## Açılamayanlar (aynı sayılmadı)", "", *(f"- [{plain(source.title)}]({source.url}): {plain(reason)}" for source, reason in unread), ""]
    if by_hand:
        lines += ["## Elle bakılanlar", "", *(f"- [{plain(source.title)}]({source.url})" for source in by_hand), ""]
    return "\n".join(lines)


def count(sources: List[Source], results: Dict[str, Dict], found: List[Finding]) -> Dict[str, int]:
    changed = {finding.source.url for finding in found if finding.state == CHANGED}
    states = Counter(CHANGED if source.url in changed else results[source.url]["durum"] for source in sources if source.url in results)
    compared = states[SAME] + states[FORMAT] + states[CHANGED] + states[MISSING]
    return {
        "toplam": len(sources), "karsilastirilan": compared, "ayni": states[SAME] + states[FORMAT], "degisen": states[CHANGED],
        "kalkmis": states[MISSING], "acilamayan": states[UNREAD],
        "bekleyen": sum(source.kind == "dosya" and source.url not in results for source in sources),
    }


# --- durum ---

def next_state(state: Dict[str, Any], now: datetime, sources: List[Source], pages: Dict[str, Dict], results: Dict[str, Dict],
               asked: Dict[str, Dict]) -> Dict[str, Any]:
    in_use = {source.url: source for source in sources}
    # Elle duzenlenen kaydin izi, kayit yenilenene kadar eskisi kalir; yoksa fark ertesi sabah unutulurdu.
    traces = {}
    for source in (source for source in sources if source.summary):
        before = _previous(source, state) or results.get(source.url, {}).get("iz", "")
        if before:
            traces[source.url] = {"iz": before, "kayit": _trace(source.record["icerik"])}
    links = {url: found for url, found in state["baglantilar"].items() if url in in_use}
    links.update({url: result["baglantilar"] for url, result in pages.items() if "baglantilar" in result})
    today = now.date().isoformat()
    unread = {}
    many = _many_unread(pages)
    for url, result in results.items():
        if result["durum"] == UNREAD:
            days = state["acilamayan"].get(url, [])
            unread[url] = days if many or today in days or url not in pages else [*days, today][-UNREAD_DAYS:]
    return {"surum": 1, "okuma": now.isoformat(timespec="seconds"), "sorulan": asked, "izler": traces, "baglantilar": links,
            "acilamayan": unread, "sayim": {}, "belge_konulari": state["belge_konulari"]}


def _many_unread(pages: Dict[str, Dict]) -> bool:
    return sum(result["durum"] == UNREAD for result in pages.values()) > MANY_UNREAD * max(1, len(pages))


def split_findings(found: List[Finding], asked: Dict[str, Dict], open_issues: set) -> Tuple[List[Finding], List[Finding], Dict[str, Dict]]:
    """(yeni sorulacaklar, sorulmus ve hala bekleyenler, yeni "sorulan"). Konusu kapatilmis fark ikisinde de yoktur."""
    new, waiting, kept = [], [], {}
    for finding in found:
        before = asked.get(finding.source.url)
        if before and before["iz"] == finding.trace:
            kept[finding.source.url] = before
            if before["konu"] in open_issues:
                waiting.append(finding)
        else:
            kept[finding.source.url] = {"iz": finding.trace, "konu": 0}
            new.append(finding)
    return new, waiting, kept


# --- veri ---

def updated_records(records: List[Dict], findings: List[Finding], now: datetime) -> List[Dict]:
    """Yalniz icerik, ozeti ve okuma tarihi degisir; baslik, tur ve kategori oldugu gibi kalir."""
    texts = {}
    for finding in findings:
        text = with_read_date(finding.text, now.date()) if finding.sheet else finding.text
        texts[finding.source.record["url"]] = text
    return [
        {**record, "icerik": texts[record["url"]], "icerik_hash": hashlib.md5(texts[record["url"]].encode("utf-8")).hexdigest(),
         "cekim_tarihi": f"{now:%Y-%m-%d %H:%M:%S}"} if record["url"] in texts else record
        for record in records
    ]


def prepare_data(findings: List[Finding], now: datetime) -> bool:
    """Veri dosyalarini yerinde gunceller (calisma klasoru sonra atilir). Baska belgenin parcasi degistiyse False."""
    from pipeline.bolum_cek import rebuild_chunks

    def texts() -> Dict[str, Counter]:
        by_source: Dict[str, Counter] = {}
        for chunk in json.loads(CHUNKS.read_text(encoding="utf-8")):
            by_source.setdefault(document_key(chunk["source_url"]), Counter())[chunk["content"]] += 1
        return by_source

    before = texts()
    records = updated_records(json.loads(KB.read_text(encoding="utf-8")), findings, now)
    KB.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    for finding in findings:
        if finding.sheet:  # tablo kaydi ek kaynaklarda da durur; satir satir testi de ayni tabloyu okur
            text = next(record["icerik"] for record in records if record["url"] == finding.source.record["url"])
            extra = json.loads(SUPPLEMENTAL.read_text(encoding="utf-8"))
            for item in extra:
                if item["url"] == finding.source.record["url"]:
                    item["icerik"] = text
            SUPPLEMENTAL.write_text(json.dumps(extra, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
            for sheet, path in SHEET_TESTS.items():
                if f"/{sheet}/" in finding.source.url:
                    path.write_text(plain_csv(finding.sheet), encoding="utf-8", newline="\n")
    if not rebuild_chunks():
        return False
    after = texts()
    allowed = {document_key(finding.source.record["url"]) for finding in findings}
    outside = [key for key in before.keys() | after.keys() if before.get(key) != after.get(key) and key not in allowed]
    if outside:
        print(f"::warning::Baska belgelerin parcalari da degisti, veri dali acilmadi: {', '.join(sorted(outside)[:10])}")
    return not outside


# --- calistirma ---

def already_read(path: Path, now: datetime) -> bool:
    return path.exists() and read_this_round(json.loads(path.read_text(encoding="utf-8")).get("okuma", ""), now)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="komut", required=True)
    commands.add_parser("yapildi").add_argument("durum", type=Path)
    tell = commands.add_parser("bildir")
    tell.add_argument("sayfa", type=Path)
    tell.add_argument("--dosyalar", type=Path)
    tell.add_argument("--onceki", type=Path)
    tell.add_argument("--durum", type=Path, required=True)
    tell.add_argument("--ozet", type=Path, required=True)
    tell.add_argument("--cikti", type=Path, required=True, help="baslik.txt, konu.md, dal.txt ve kapat.txt")
    tell.add_argument("--acik", default="", help="acik konu numaralari, virgulle")
    tell.add_argument("--repo", default="numancirpan/Chatbot")
    args = parser.parse_args(argv)
    now = datetime.now(ISTANBUL)
    if args.komut == "yapildi":
        return 0 if already_read(args.durum, now) else 1

    state = dict(EMPTY_STATE)
    if args.onceki and args.onceki.exists():
        state = json.loads(args.onceki.read_text(encoding="utf-8"))
    sources = load_sources()
    pages = json.loads(args.sayfa.read_text(encoding="utf-8"))["sonuc"]
    if _many_unread(pages):
        print("::warning::Sayfalarin cogu acilmadi, karsilastirma sayilmadi; sonraki taramada yeniden denenir.")
        return 0
    files, read = merge_files(args.dosyalar)
    reviewed = reviewed_files()
    results = {**{source.url: resolve(source, files[source.url], reviewed) for source in sources if source.url in files}, **pages}
    found = find(sources, results, state)
    open_issues = {int(number) for number in args.acik.split(",") if number}
    new, waiting, asked = split_findings(found, state["sorulan"], open_issues)
    links = link_changes(sources, pages, state["baglantilar"])

    after = next_state(state, now, sources, pages, results, asked)
    after["sayim"] = count(sources, results, found)
    args.ozet.write_text(summary_text(now, sources, results, found, new, read, after), encoding="utf-8", newline="\n")
    args.cikti.mkdir(parents=True, exist_ok=True)
    if links:  # belge listesi degisen sayfayi soran konu kendiliginden kapanmaz
        after["belge_konulari"] = [*after["belge_konulari"], {"konu": 0}]
    if new or links:
        ready = [finding for finding in [*new, *waiting] if finding.text]
        branch = f"veri/kaynak-{now:%Y%m%d-%H%M}" if ready and any(finding.text for finding in new) else ""
        if branch and not prepare_data(ready, now):
            branch = ""
        if branch:
            (args.cikti / "dal.txt").write_text(branch, encoding="utf-8")
        held = sum(bool(finding.text) for finding in waiting)
        (args.cikti / "baslik.txt").write_text(f"{len(new) + len(links)} kaynak bizdekinden farklı ({now:%d.%m.%Y})", encoding="utf-8")
        (args.cikti / "konu.md").write_text(issue_body(new, links, held, branch, args.repo), encoding="utf-8")
    # Butun farklari giderilen (verisi yenilenen) konular kapanir.
    done = {item["konu"] for item in state["sorulan"].values()} - {item["konu"] for item in [*asked.values(), *state["belge_konulari"]]}
    (args.cikti / "kapat.txt").write_text("\n".join(map(str, sorted(done & open_issues))), encoding="utf-8")
    args.durum.write_text(json.dumps(after, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(", ".join(f"{name} {value}" for name, value in after["sayim"].items()) + f", yeni soru {len(new) + len(links)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
