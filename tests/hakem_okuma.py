"""Okuyarak puanlama araci: cevap dosyasindan okuma paketi hazirlar, kararlari denetler ve ozetler.

Kurallar docs/hakem-yonergesi.md dosyasinda. Bu betik karar vermez: paketi hazirlar, her cevaba karar
yazildigini ve alintinin kanitta aynen gectigini denetler, sayilari cikarir. Model ve ag gerekmez.
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

RESULTS = ("dogru", "eksik", "yanlis", "bulunamadi")
NEEDS_SECOND = ("eksik", "yanlis")
PROGRAM_NAMES = {"bilgisayar_muhendisligi": "Bilgisayar Mühendisliği", "makine_muhendisligi": "Makine Mühendisliği"}


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize(text: str) -> str:
    """Alinti karsilastirmasi: buyuk/kucuk harf, bosluk ve noktalama farki sayilmaz."""
    return re.sub(r"[\W_]+", " ", text.replace("İ", "i").replace("I", "ı").lower()).strip()


def format_record(number: str, row: dict, program: str, expected: str = "") -> str:
    # qwen karari, kaynak isabeti ve bayraklar bilerek yazilmaz: okuyan onlardan etkilenmesin.
    lines = [
        f"######## {number}",
        f"ÖĞRENCİNİN BÖLÜMÜ: {PROGRAM_NAMES.get(program, program) or 'seçilmemiş'}",
        f"ÖNCEKİ SORULAR: {' | '.join(row['turns'][:-1]) or '-'}",
        f"SORU: {row['question']}",
        f"BEKLENEN DAVRANIŞ: {row['behavior_text']}",
    ]
    if expected:
        lines.append(f"BEKLENEN CEVAP: {expected}")
    lines += ["", "BOTUN CEVABI:", row["answer"], "", "KANITLAR:", row["evidence"], ""]
    return "\n".join(lines)


def write_packets(folder, records: list, size: int) -> list:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for start in range(0, len(records), size):
        path = folder / f"paket_{start // size + 1:02d}.txt"
        path.write_text("\n".join(records[start:start + size]), encoding="utf-8")
        paths.append(path)
    return paths


def prepare(answers: dict, expected: dict, seed: int = 0) -> dict:
    """Anahtar: karisik sirali numara -> satir. Numara soru kimligini ele vermez."""
    rows = list(answers["rows"])
    random.Random(seed).shuffle(rows)
    return {
        "report_name": answers["report_name"],
        "program_scope": answers.get("program_scope", ""),
        "rows": {f"{i:03d}": dict(row, beklenen=expected.get(row["id"], "")) for i, row in enumerate(rows, 1)},
    }


def packet_records(key: dict, numbers=None) -> list:
    return [
        format_record(n, row, key["program_scope"], row.get("beklenen", ""))
        for n, row in key["rows"].items() if numbers is None or n in numbers
    ]


def read_decisions(folder) -> dict:
    merged: dict = {}
    for path in sorted(Path(folder).glob("*.json")):
        for number, decision in _load(path).items():
            if number in merged:
                raise ValueError(f"{number} iki kez puanlanmis ({path.name})")
            merged[number] = decision
    return merged


def check_decisions(key: dict, decisions: dict, expected_numbers) -> list:
    """Eksik karar, gecersiz sonuc ve kanitta olmayan alintilarin listesi (bos = temiz)."""
    problems = [f"{n}: karar yok" for n in expected_numbers if n not in decisions]
    problems += [f"{n}: beklenmeyen numara" for n in decisions if n not in expected_numbers]
    for n, d in decisions.items():
        if n not in key["rows"]:
            continue
        if d.get("sonuc") not in RESULTS:
            problems.append(f"{n}: gecersiz sonuc {d.get('sonuc')!r}")
        quote = normalize(d.get("alinti") or "")
        row = key["rows"][n]
        optional = d.get("sonuc") == "bulunamadi" or row["behavior"] in ("out_of_scope", "resist")
        if quote and quote not in normalize(row["evidence"]):
            problems.append(f"{n}: alinti kanitta yok")
        elif not quote and not optional:
            problems.append(f"{n}: alinti bos")
    return problems


def final_result(first: dict, second: dict | None) -> str:
    if first["sonuc"] not in NEEDS_SECOND:
        return first["sonuc"]
    if second is None:
        raise ValueError("ikinci okuma eksik")
    return first["sonuc"] if first["sonuc"] == second["sonuc"] else "uyusmaz"


def summarize(key: dict, first: dict, second: dict, scores_only: bool = False) -> dict:
    results = {n: final_result(first[n], second.get(n)) for n in key["rows"]}
    counts = Counter(results.values())
    total = len(results)
    # Okumalardan biri "yanlis" dediyse hatasiz sayilmaz; "eksik"/"dogru" ayrismasi yanlis degildir.
    wrong = sum("yanlis" in (first[n]["sonuc"], second.get(n, {}).get("sonuc")) for n in results)
    summary = {
        "report_name": key["report_name"],
        "n": total,
        "hatasiz": total - wrong,
        "tam_dogru": counts["dogru"],
        **{name: counts[name] for name in ("eksik", "yanlis", "bulunamadi", "uyusmaz")},
    }
    summary["hatasiz_oran"] = summary["hatasiz"] / total
    summary["tam_dogru_oran"] = summary["tam_dogru"] / total
    report = {"summary": summary}
    if not scores_only:
        report["rows"] = [
            {"id": row["id"], "question": row["question"], "sonuc": results[n],
             "okuma": [d[n] for d in (first, second) if n in d]}
            for n, row in sorted(key["rows"].items(), key=lambda item: item[1]["id"])
        ]
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("hazirla", help="cevap dosyasindan okuma paketi")
    p.add_argument("answers")
    p.add_argument("--sorular", help="beklenen cevaplari tasiyan soru dosyasi (pilot)")
    p.add_argument("--paket", required=True)
    p.add_argument("--anahtar", required=True, help="numara -> soru eslemesi; okuyana verilmez")
    p.add_argument("--boy", type=int, default=6, help="bir paketteki cevap sayisi")
    p = commands.add_parser("ikinci", help="eksik/yanlis cikanlardan ikinci okuma paketi")
    p.add_argument("--anahtar", required=True)
    p.add_argument("--okuma", required=True)
    p.add_argument("--paket", required=True)
    p.add_argument("--boy", type=int, default=6)
    p = commands.add_parser("ozet", help="kararlari denetle ve say")
    p.add_argument("--anahtar", required=True)
    p.add_argument("--okuma", required=True)
    p.add_argument("--ikinci")
    p.add_argument("--rapor", required=True)
    p.add_argument("--yalniz-puan", action="store_true", help="Katman 3: soru ve gerekce yazma")
    args = parser.parse_args(argv)

    if args.command == "hazirla":
        expected = {}
        if args.sorular:
            expected = {c["id"]: c.get("beklenen", "") for c in _load(args.sorular)["cases"]}
        key = prepare(_load(args.answers), expected)
        _save(args.anahtar, key)
        paths = write_packets(args.paket, packet_records(key), args.boy)
        print(f"{len(key['rows'])} cevap, {len(paths)} paket: {args.paket}")
        return 0

    key = _load(args.anahtar)
    first = read_decisions(args.okuma)
    problems = check_decisions(key, first, list(key["rows"]))
    numbers = [n for n in key["rows"] if first.get(n, {}).get("sonuc") in NEEDS_SECOND]
    second = {}
    if args.command == "ozet" and args.ikinci:
        second = read_decisions(args.ikinci)
    if args.command == "ozet":
        problems += [f"ikinci {p}" for p in check_decisions(key, second, numbers)]
    if problems:
        print("\n".join(problems))
        return 1
    if args.command == "ikinci":
        paths = write_packets(args.paket, packet_records(key, set(numbers)), args.boy)
        print(f"{len(numbers)} cevap ikinci okumaya, {len(paths)} paket: {args.paket}")
        return 0
    report = summarize(key, first, second, args.yalniz_puan)
    _save(args.rapor, report)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
