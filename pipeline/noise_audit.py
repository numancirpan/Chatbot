"""Read-only noise audit for data/chunks.json.

Flags chunks that are likely retrieval noise (unit-name lists, crawl boilerplate,
duplicates) with an explainable reason. Never writes chunks.json.

    python pipeline/noise_audit.py [--write-report] [--self-test]
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data" / "chunks.json"
REPORT = ROOT / "data" / "reports" / "noise_audit_latest.md"

# Regulation text is never flagged by the soft heuristics (only exact duplicates).
PROTECT_RE = re.compile(r"\bmadde\s*\d|yönetmeli|yönerge|\bstaj|işyeri eğitimi|\bbm\s?[34]99", re.I)
# Words that make up faculty/department/program names.
UNIT_WORDS = {
    "mühendisliği", "fakültesi", "bölümü", "yüksekokulu", "meslek", "programı", "çift",
    "anadal", "yandal", "yan", "dal", "teknolojisi", "teknolojileri", "(nö)", "(iö)",
    "bilgisayar", "biyomedikal", "endüstri", "elektrik-elektronik", "makine", "mekatronik",
    "inşaat", "orman", "ağaç", "işleri", "çevre", "peyzaj", "mimarlığı", "mühendislik",
    "teknoloji", "işletme", "ziraat", "tıp", "(ingilizce)", "ingilizce", "fen", "edebiyat",
}
UPDATE_STAMP_RE = re.compile(r"güncell?en(?:me|di)|güncelleme", re.I)

# Control/C1 chars left by PDF extraction of fonts with broken encodings.
MOJIBAKE_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")

# Thresholds tuned by manual inspection: lower values hit academic calendars and
# real announcements that sit behind repeated nav breadcrumbs.
UNIT_SHARE_MIN = 0.55       # share of tokens that are unit-name words
REPEAT_TRIGRAM_MIN = 0.8    # share of word trigrams occurring 2+ times in the chunk ...
UNIQUE_RATIO_MAX = 0.3      # ... and few distinct words
STAMP_MIN = 3               # "Güncellenme Tarihi" stamps -> schedule link list ...
STAMP_COVER_MIN = 0.5       # ... covering most of the chunk (~12 tokens per stamped link)
MOJIBAKE_MIN = 0.1
NEAR_DUP_JACCARD = 0.9


def norm(text):
    """Turkish-aware lowercase: I->ı, İ->i before lower()."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def tokens(text):
    return re.findall(r"[\w()\-]+", norm(text))


def unit_share(toks):
    return sum(t in UNIT_WORDS for t in toks) / len(toks) if toks else 0.0


def repeated_trigram_share(toks):
    grams = list(zip(toks, toks[1:], toks[2:]))
    if len(grams) < 10:
        return 0.0
    counts = Counter(grams)
    return sum(1 for g in grams if counts[g] > 1) / len(grams)


def shingles(toks, n=5):
    return {tuple(toks[i:i + n]) for i in range(max(1, len(toks) - n + 1))}


def audit(chunks):
    """Return {chunk_id: [reasons]}; first occurrence of a duplicate is kept."""
    flags = defaultdict(list)
    toks = {c["chunk_id"]: tokens(c["content"]) for c in chunks}

    seen_exact, index, shing = {}, defaultdict(set), {}
    for c in chunks:
        cid, t, text = c["chunk_id"], toks[c["chunk_id"]], c["content"]
        # Tablo satirlari (pipeline/pdf_tables.py) baslik ve sutun adlarini her satirda yineler; yalniz
        # sayilari farkli iki parca (kontenjan, ucret) birbirinin "neredeyse kopyasi" sayilip silinmemeli.
        protected = bool(PROTECT_RE.search(text)) or c.get("chunk_tipi") == "tablo"
        key = " ".join(t)
        if key in seen_exact:
            flags[cid].append(f"exact_duplicate of {seen_exact[key]}")
            continue
        seen_exact[key] = cid
        # Near duplicates: candidates share any 5-gram shingle (inverted index).
        sh = shingles(t)
        cands = Counter(o for s in sh for o in index[s])
        for other, _ in cands.most_common(5):
            j = len(sh & shing[other]) / len(sh | shing[other])
            if j >= NEAR_DUP_JACCARD and not protected:
                flags[cid].append(f"near_duplicate of {other} (jaccard={j:.2f})")
                break
        shing[cid] = sh
        for s in sh:
            index[s].add(cid)
        if protected:
            continue
        moji = len(MOJIBAKE_RE.findall(text)) / max(1, len(text))
        if moji >= MOJIBAKE_MIN:
            flags[cid].append(f"mojibake (control_chars={moji:.2f})")
            continue
        us, rt = unit_share(t), repeated_trigram_share(t)
        uniq = len(set(t)) / max(1, len(t))
        if us >= UNIT_SHARE_MIN:
            flags[cid].append(f"unit_name_list (unit_share={us:.2f})")
        elif rt >= REPEAT_TRIGRAM_MIN and uniq <= UNIQUE_RATIO_MAX:
            flags[cid].append(f"repetitive (repeated_trigrams={rt:.2f}, unique={uniq:.2f})")
        stamps = len(UPDATE_STAMP_RE.findall(text))
        if stamps >= STAMP_MIN and stamps * 12 / len(t) >= STAMP_COVER_MIN:
            flags[cid].append(f"update_stamp_list ({stamps} stamps)")
    return flags


def render(chunks, flags):
    by_id = {c["chunk_id"]: c for c in chunks}
    reasons = Counter(r.split(" ")[0] for rs in flags.values() for r in rs)
    lines = ["# Noise audit (read-only heuristics)", "",
             f"Chunks: {len(chunks)} | flagged: {len(flags)}", "",
             "| reason | count |", "|---|---|"]
    lines += [f"| {r} | {n} |" for r, n in reasons.most_common()]
    lines += ["", "| chunk_id | title | reasons | preview |", "|---|---|---|---|"]
    for cid, rs in flags.items():
        c = by_id[cid]
        prev = re.sub(r"\s+", " ", MOJIBAKE_RE.sub("?", c["content"]))[:140].replace("|", "/")
        lines.append(f"| {cid} | {c['source_title'][:40]} | {'; '.join(rs)} | {prev} |")
    return "\n".join(lines) + "\n"


def self_test():
    assert norm("IŞIK İzmir") == "ışık izmir"
    names = tokens("Bilgisayar Mühendisliği Makine Mühendisliği " * 5)
    assert unit_share(names) == 1.0 and repeated_trigram_share(names) > 0.8
    prose = tokens("Öğrenci staj başvurusunu dönem başında danışmanına yapar ve onay alır. " * 1
                   + "Staj süresi otuz iş günüdür, raporlar bölüm komisyonunca değerlendirilir.")
    assert unit_share(prose) < 0.2 and repeated_trigram_share(prose) == 0.0
    base = {"source_url": "u", "source_title": "t"}
    law = dict(base, chunk_id="a", content="MADDE 5- Bilgisayar Mühendisliği Makine Mühendisliği " * 4)
    lst = dict(base, chunk_id="b", content="Bilgisayar Mühendisliği Makine Mühendisliği " * 6)
    dup = dict(base, chunk_id="c", content="  " + lst["content"].replace(" ", "\n"))
    f = audit([law, lst, dup])
    assert "a" not in f and "b" in f and f["c"][0].startswith("exact_duplicate")
    garbage = dict(base, chunk_id="d", content="\x83\x8f\x83\x03\x98\x87 ab " * 5)
    assert audit([garbage])["d"][0].startswith("mojibake")
    print("self-test OK")


def apply(chunks, flags):
    """Isaretli chunk'lari cikar; kopyanin URL'si saklanan chunk'in alt_urls alanina gecer."""
    by_id = {c["chunk_id"]: c for c in chunks}
    for cid, reasons in flags.items():
        dup = next((r for r in reasons if r.startswith(("exact_duplicate of ", "near_duplicate of "))), None)
        if dup:
            kept = by_id[dup.split(" of ")[1].split()[0]]
            url = by_id[cid]["source_url"]
            if url != kept["source_url"] and url not in kept.setdefault("alt_urls", []):
                kept["alt_urls"].append(url)
    return [c for c in chunks if c["chunk_id"] not in flags]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-report", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--apply", action="store_true", help="chunks.json'u yerinde temizler (DB'yi sonra --rebuild edin)")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
    report = render(chunks, audit(chunks))
    sys.stdout.write(report)
    if args.write_report:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(report, encoding="utf-8")
    if args.apply:
        flags = audit(chunks)
        cleaned = apply(chunks, flags)
        CHUNKS.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{len(chunks) - len(cleaned)} chunk cikarildi, {len(cleaned)} kaldi -> {CHUNKS}")


if __name__ == "__main__":
    main()
