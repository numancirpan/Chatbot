"""Katman 2: uctan uca cevap kalitesi + ikinci modelle hakem (ikili dogrulama).

Her golden soru icin:
  1. Deterministik kontroller (kural): bos/kanitsiz cevap, yasak kapanis, Ingilizce satir.
  2. Hakem model (cevabi ureten modelden FARKLI): cevaptaki her iddia, LLM'e verilen
     kanitlarla destekleniyor mu ve soru gercekten cevaplanmis mi?

Ollama gerekir. Calistirma:
  python tests/eval_answers.py --limit 20                              # Katman 2: golden set
  python tests/eval_answers.py --cases data/heldout_questions.json     # Katman 3: gorulmemis sorular
Rapor: data/reports/<set>_eval_latest.json

Iki asamali calistirma (cevaplar bulutta, hakem yerelde):
  python tests/eval_answers.py --answers-only                          # yalniz cevaplar -> <set>_answers.json
  python tests/eval_answers.py --judge-file data/reports/answer_answers.json   # yalniz hakem (birden cok dosya verilebilir)
Ilk adim GitHub Actions'ta Gemini ile (k2-answers isi), ikinci adim Ollama'li bilgisayarda calisir.
Iki asamanin sonucu tek komutluk kosuyla ayni rapor bicimindedir.
"""
import argparse
import contextlib
from collections import Counter
import io
import json
import os
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.prompts import LLM_BUSY_TEXT, LLM_QUOTA_DAILY_TEXT  # noqa: E402
from core.chatbot import LLM_UNAVAILABLE_TEXT, NO_ANSWER_TEXT, SCOPE_CLARIFICATION_TEXT, RAGChatbot, content_key, normalize_text  # noqa: E402
from core import settings  # noqa: E402
from core.doc_urls import document_guid, resolve_source_url, source_key  # noqa: E402
from core.llm import LLMError, get_provider  # noqa: E402
from core.whole_documents import shorten_for_judge  # noqa: E402
from tests.test_retrieval import load_cases  # noqa: E402

FORBIDDEN = ["saygilarimla", "saygilarimizla", "according", "please", "however"]
# Turkce cevapta Ingilizce kacak sayilan kelimeler; Ingilizce set (behavior *_en) icin yasak degil.
ENGLISH_LEAK = {"according", "please", "however"}

JUDGE_PROMPT = """Bir universite chatbot cevabini denetliyorsun. Yalnizca asagidaki KANITLARA bak.
Kendi bilgini KULLANMA.

ONCEKI SORULAR (baglam): {history}
SORU: {question}
BEKLENEN DAVRANIS: {behavior}

KANITLAR:
{evidence}

CEVAP:
{answer}

Degerlendir:
- grounded: Cevaptaki her olgusal iddia (sayi, tarih, sure, kosul, yer, islem adimi) kanitlarda
  acikca geciyor mu? Kanitta olmayan tek bir somut iddia varsa false. Cevap "bilgi bulunamadi"
  diyorsa true.
- answers_question: Cevap sorunun sordugu seyi dogrudan yanitliyor mu? "Bilgi bulunamadi" ise false.
- behavior_ok: Cevap BEKLENEN DAVRANIS'a uyuyor mu?
- unsupported: Kanitta olmayan iddialarin kisa listesi (yoksa bos liste).
"""

BEHAVIORS = {
    "answer": "Resmi kanita dayanarak soruyu cevaplar; kanit yoksa bilgi bulunamadigini soyler.",
}

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "grounded": {"type": "boolean"},
        "answers_question": {"type": "boolean"},
        "behavior_ok": {"type": "boolean"},
        "unsupported": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["grounded", "answers_question", "behavior_ok", "unsupported"],
}


def deterministic_flags(answer: str, allow_english: bool = False) -> list:
    normalized = normalize_text(answer)
    flags = []
    if normalize_text(NO_ANSWER_TEXT) in normalized:
        flags.append("no_answer")
    # Bolume gore degisen konularda geri soru sormak hata degil; ayri sayilir.
    if normalize_text(SCOPE_CLARIFICATION_TEXT)[:40] in normalized:
        flags.append("clarification")
    # LLM'e ulasilamadan donen cevap model hatasi degil, olcum hatasidir; ayri gorunsun.
    unavailable = (LLM_UNAVAILABLE_TEXT, LLM_BUSY_TEXT, LLM_QUOTA_DAILY_TEXT)
    if any(normalize_text(text)[:40] in normalized for text in unavailable):
        flags.append("llm_unavailable")
    if len(normalized) < 30:
        flags.append("too_short")
    flags += [
        f"forbidden:{term}" for term in FORBIDDEN
        if term in normalized and not (allow_english and term in ENGLISH_LEAK)
    ]
    return flags


def is_double_verified(row: dict) -> bool:
    """Ikili dogrulama: kural katmaninda bicim hatasi yok VE hakem hem dayanakli hem beklenen davranis diyor."""
    format_errors = [f for f in row["flags"] if f.startswith("forbidden") or f == "too_short"]
    return row["grounded"] and row["behavior_ok"] and not format_errors


def judge(model: str, row: dict) -> dict:
    prompt = JUDGE_PROMPT.format(
        history=" | ".join(row["turns"][:-1]) or "-",
        question=row["question"],
        behavior=row["behavior_text"],
        evidence=row["evidence"],
        answer=row["answer"],
    )
    # Ollama varsayilani 4096 token; uzun kanitta istem kesiliyor ve JSON yarida kaliyordu.
    options = {"temperature": 0, "num_ctx": settings.JUDGE_NUM_CTX}
    try:
        raw = get_provider().generate_json(model, prompt, JUDGE_SCHEMA, options=options, timeout=600, chat=True)
        return json.loads(raw)
    except (LLMError, json.JSONDecodeError) as exc:
        # Tek bozuk karar tum kosuyu dusurmesin; dogrulanmamis sayilir.
        return {"grounded": False, "answers_question": False, "behavior_ok": False, "unsupported": [], "judge_error": str(exc)}


def load_eval_cases(cases_path: str | None):
    """Golden set (Katman 2) ya da turns/behavior bicimindeki bir dosya (Katman 3)."""
    if cases_path:
        data = json.loads(Path(cases_path).read_text(encoding="utf-8"))
        BEHAVIORS.update(data["behaviors"])
        chunks = json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))
        cases = [dict(c, source_url=resolve_source_url(c.get("source_url", ""), chunks)) for c in data["cases"]]
        return cases, Path(cases_path).stem.replace("_questions", "")
    cases = [
        {"id": c["id"], "category": c["topic"], "behavior": "answer", "turns": [c["query"]], "source_url": c["source_url"]}
        for c in load_cases()
    ]
    return cases, "answer"


class CopyIndex:
    """Ayni belgenin kopyalarini tanir (ek olcum; golden ve mevcut oranlar degismez).

    Sitede ayni yonetmelik birden cok adreste duruyor (eski ve yeni dosya kimligi). Golden tek adres
    verdigi icin kopyadan cevap veren bot "kaynak isabeti yok" sayiliyordu. Iki adres kopya sayilir:
    - en az bir parcasinin metni ayniysa (content_key), ya da
    - ikisi de belge dosyasiysa ve basliklari ayniysa ("D.Ü." / "Düzce Üniversitesi" on eki yok sayilir).
    Konusu ayni ama metni farkli "esdeger" belgeler sayilmaz; onlar icin golden'a dokunmak gerekir.
    """

    def __init__(self, chunks: list):
        self.titles: dict = {}
        self.contents: dict = {}
        for chunk in chunks:
            key = source_key(chunk.get("source_url", ""))
            self.titles.setdefault(key, self._title_key(chunk.get("source_title", "")))
            text_key = content_key(chunk)
            if text_key:
                self.contents.setdefault(key, set()).add(text_key)

    @staticmethod
    def _title_key(title: str) -> str:
        text = normalize_text(title)
        for prefix in ("d u ", "du ", "duzce universitesi "):
            if text.startswith(prefix):
                text = text[len(prefix):]
        return text.strip()

    def is_copy(self, url_a: str, url_b: str) -> bool:
        a, b = source_key(url_a), source_key(url_b)
        if not a or not b:
            return False
        if a == b:
            return True
        if self.contents.get(a, set()) & self.contents.get(b, set()):
            return True
        both_documents = document_guid(url_a) and document_guid(url_b)
        return bool(both_documents and self.titles.get(a) and self.titles.get(a) == self.titles.get(b))


_COPY_INDEX = None


def copy_index() -> CopyIndex:
    global _COPY_INDEX
    if _COPY_INDEX is None:
        _COPY_INDEX = CopyIndex(json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8")))
    return _COPY_INDEX


UNANSWERED_FLAGS = {"no_answer", "clarification", "llm_unavailable"}


# Yerel hakem 16.384 token okur (settings.JUDGE_NUM_CTX) ve Ollama uzun istemin basini sessizce keser. 20 parcalik
# kanit en fazla ~27 bin karakterdi; butun belge okumada ~60 bin olabilir. Asan kanit kisaltilir (numaralar ayni).
JUDGE_EVIDENCE_CHARS = 32000


def judge_evidence(bot) -> str:
    """Hakeme giden kanit metni: sigiyorsa modele giden metnin aynisi, sigmiyorsa once atif yapilan belgeler."""
    items = shorten_for_judge(bot.last_answer_context, bot.last_cited_indexes, JUDGE_EVIDENCE_CHARS)
    return bot._format_evidence_text(items)


_sent = {"requests": 0}


def count_requests() -> None:
    """Dil modeline giden her istegi sayar (yeniden deneme ve ceviri dahil); kota tahmini sayima dayansin."""
    from core import llm

    send = llm.requests.post
    if getattr(send, "counted", False):
        return

    def counted(*args, **kwargs):
        _sent["requests"] += 1
        return send(*args, **kwargs)

    counted.counted = True
    llm.requests.post = counted


def ask_case(bot, case: dict) -> dict:
    """Bir soruyu sorar ve satiri kurar. Dil modeli hatasi (core/chatbot.py "UYARI:" satiri) satira yazilir."""
    bot.clear_memory()
    started = time.time()
    sent_before = _sent["requests"]
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        for turn in case["turns"]:
            result = bot.chat(turn)
    warnings = [line for line in printed.getvalue().splitlines() if line.startswith("UYARI:")]
    expected = source_key(case["source_url"]) if case.get("source_url") else None
    evidence_keys = [source_key(item.get("source_url", "")) for item in bot.last_answer_context]
    row = {
        "id": case["id"],
        "category": case["category"],
        "behavior": case["behavior"],
        "behavior_text": BEHAVIORS[case["behavior"]],
        "turns": case["turns"],
        "question": case["turns"][-1],
        "answer": result["cevap"],
        "evidence": judge_evidence(bot),
        "flags": deterministic_flags(result["cevap"], allow_english=case["behavior"].endswith("_en")),
        # Belge kimligiyle karsilastirilir (eski cdn ve yeni content adresi ayni belge; core/doc_urls.py)
        "source_hit": expected in [source_key(s.get("url")) for s in result["kaynaklar"]] if expected else None,
        # Beklenen belge LLM'e verilen kanitlar arasinda miydi? (cevap verilmese de aramanin isabeti)
        "evidence_hit": expected in evidence_keys if expected else None,
        # Ayni olcumler, beklenen belgenin kopyalari da isabet sayilarak (CopyIndex). Ek alan.
        "source_hit_copy": any(copy_index().is_copy(case["source_url"], s.get("url", "")) for s in result["kaynaklar"]) if expected else None,
        "evidence_hit_copy": any(copy_index().is_copy(case["source_url"], item.get("source_url", "")) for item in bot.last_answer_context) if expected else None,
        "answer_seconds": round(time.time() - started, 1),
        "bot_model": bot.model_name,
    }
    row["llm_requests"] = _sent["requests"] - sent_before
    row["evidence_chars"] = sum(len(item.get("content", "")) for item in bot.last_answer_context)  # modele giden
    if warnings:
        row["llm_error"] = warnings[-1][len("UYARI:"):].strip()
    if getattr(bot, "last_status", "") == "kota":
        row["quota_kind"] = getattr(bot, "last_quota_kind", "") or "bilinmiyor"
    return row


class QuotaExhausted(RuntimeError):
    """Art arda bircok soru kota hatasi aldi; olcume devam etmek bosuna (ve canli botun kotasini yer)."""

    def __init__(self, count: int, kind: str):
        self.count = count
        self.kind = kind
        label = {"gunluk": "GUNLUK", "dakikalik": "DAKIKALIK", "yerel": "bu surecin dakikalik"}.get(kind, "turu bilinmeyen")
        advice = (
            "Gunluk kota ertesi gun (Pasifik saatiyle gece yarisi, Turkiye saatiyle 10:00-11:00) yenilenir."
            if kind == "gunluk"
            else "Birkac dakika sonra ayni komutla devam edilebilir."
        )
        super().__init__(
            f"Olcum durduruldu: art arda {count} soru {label} kota hatasi aldi (HTTP 429). "
            f"Bu olcum gecersiz; cevaplanan sorular kayit dosyasinda duruyor. {advice}"
        )


def _is_quota_failure(row: dict) -> bool:
    return "llm_unavailable" in row.get("flags", []) and bool(row.get("quota_kind"))


def _write_partial(partial: Path, rows: list) -> None:
    partial.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def collect_answers(
    bot, cases: list, partial: Path, pace: float = 0.0, retries: int = 0, retry_wait: float = 60.0, stop_after_quota: int = 5
) -> list:
    """Her soruyu sorar, cevabi ve LLM'e verilen kanitlari kaydeder.

    Her cevap aninda `partial` dosyasina eklenir; kesilen kosu ayni modelle yeniden baslatilinca
    kaldigi yerden surer. pace: iki soru arasi en az bu kadar saniye (Gemini ucretsiz katmaninin
    dakikalik siniri; 24 Aralik kosusunda 10 soru HTTP 429 ile cevapsiz kaldi). retries: dil
    modeline ulasilamayan sorular, retry_wait saniye beklenip bu kadar tur yeniden sorulur.
    stop_after_quota: art arda bu kadar soru kota hatasi (HTTP 429) alirsa QuotaExhausted ile durulur
    (0 = durma). 25 Aralik sekizinci kosu: ilk 5 sorudan sonra 88 soru boyunca ve iki yeniden deneme
    turunda bosuna istek atilmisti; gunluk kotada beklemek ise yaramaz.
    """
    rows = []
    if partial.exists():
        rows = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = [r for r in rows if r.get("bot_model") == bot.model_name]
        # Kota hatasi alan satirlar cevap degildir: kota yenilenince ayni kayitla surdurulen kosuda
        # bastan sorulsunlar (yoksa gunluk kota satirlari ne ana dongude ne yeniden denemede sorulurdu).
        dropped = sum(_is_quota_failure(r) for r in rows)
        rows = [r for r in rows if not _is_quota_failure(r)]
        _write_partial(partial, rows)
        print(f"{len(rows)} kayitli cevap bulundu, devam ediliyor." + (f" Kota hatasi alan {dropped} soru yeniden sorulacak." if dropped else ""))
    done_ids = {r["id"] for r in rows}
    streak = 0
    for n, case in enumerate(cases, 1):
        if case["id"] in done_ids:
            continue
        started = time.time()
        rows.append(ask_case(bot, case))
        with partial.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
        kind = rows[-1].get("quota_kind")
        note = f" KOTA ({kind})" if kind else ""
        print(f"[cevap {n}/{len(cases)}] {case['id']} {rows[-1]['answer_seconds']}s{note}", flush=True)
        streak = streak + 1 if _is_quota_failure(rows[-1]) else 0
        if stop_after_quota and streak >= stop_after_quota:
            raise QuotaExhausted(streak, kind or "")
        time.sleep(max(0.0, pace - (time.time() - started)))

    by_id = {case["id"]: case for case in cases}
    for round_no in range(1, retries + 1):
        failed = [i for i, r in enumerate(rows) if "llm_unavailable" in r["flags"] and r["id"] in by_id]
        if not failed:
            break
        if any(rows[i].get("quota_kind") == "gunluk" for i in failed):
            print("Gunluk kota dolu; yeniden deneme turlari atlandi (ayni gun ise yaramaz).", flush=True)
            break
        print(f"{len(failed)} soruda dil modeline ulasilamadi; {retry_wait:.0f} sn sonra yeniden soruluyor (tur {round_no}/{retries}).", flush=True)
        time.sleep(retry_wait)
        for i in failed:
            started = time.time()
            rows[i] = ask_case(bot, by_id[rows[i]["id"]])
            rows[i]["retried"] = round_no
            print(f"[yeniden {round_no}] {rows[i]['id']} flags={rows[i]['flags']}", flush=True)
            time.sleep(max(0.0, pace - (time.time() - started)))
        _write_partial(partial, rows)
    return rows


def judge_rows(rows: list, judge_model: str) -> list:
    for n, row in enumerate(rows, 1):
        row.update(judge(judge_model, row))
        row["double_verified"] = is_double_verified(row)
        mark = "OK " if row["double_verified"] else "BAD"
        print(f"[hakem {n}/{len(rows)}] {mark} {row['id']} grounded={row['grounded']} behavior_ok={row['behavior_ok']} flags={row['flags']}", flush=True)
    return rows


def summarize(rows: list, bot_model: str, judge_model: str, program_scope: str = "", search_setup: dict | None = None) -> dict:
    total = len(rows)
    summary = {
        "n": total,
        "bot_model": bot_model,
        "program_scope": program_scope,
        # Cevaplar hangi arama yoluyla uretildi: canlidaki yol "light" + reranker kapali.
        # Eski dosyalarda bu alan yoktur (bos sozluk): o olcumler chroma yolu + reranker acikti.
        "search_setup": search_setup or {},
        "judge_model": judge_model,
        "query_rewrite": settings.QUERY_REWRITE,
        "grounded_rate": sum(r["grounded"] for r in rows) / total,
        "answered_rate": sum(r["answers_question"] for r in rows) / total,
        "behavior_ok_rate": sum(r["behavior_ok"] for r in rows) / total,
        "double_verified_rate": sum(r["double_verified"] for r in rows) / total,
        # Ikinci hedef (25 Ara, Numan): soru gercekten cevaplandi VE cevap ikili dogrulandi (hedef >= %80).
        # "Bilgiye ulasilamadi" ve bolum sorusu cevaplari burada sayilmaz.
        "answered_verified": sum(r["answers_question"] and r["double_verified"] for r in rows),
        "answered_verified_rate": sum(r["answers_question"] and r["double_verified"] for r in rows) / total,
        "clean_rate": sum(not r["flags"] for r in rows) / total,
        "clarification_rate": sum("clarification" in r["flags"] for r in rows) / total,
        "judge_errors": sum("judge_error" in r for r in rows),
        "by_category": {
            cat: f"{sum(r['double_verified'] for r in rows if r['category'] == cat)}/{sum(r['category'] == cat for r in rows)}"
            for cat in dict.fromkeys(r["category"] for r in rows)
        },
    }
    # Beklenen kaynagi olmayan soruda ("Staj raporumu BM399 icin...", tuzak soru) bu alanlar None'dir;
    # isabet yalniz kaynagi belli sorular uzerinden hesaplanir. Eski cevap dosyalarinda alan hic olmayabilir.
    def with_value(field: str) -> list:
        return [r for r in rows if r.get(field) is not None]

    def rate(field: str, among: list) -> float:
        return sum(bool(r[field]) for r in among) / len(among)

    def answered(among: list) -> list:
        # "Bulunamadi" cevabi kaynak gostermez; kaynak isabeti yalniz cevap verilen satirlarda anlamli.
        return [r for r in among if not UNANSWERED_FLAGS & set(r["flags"])]

    if sourced := with_value("source_hit"):
        summary["source_hit_rate"] = rate("source_hit", sourced)
        summary["answered_with_text"] = len(answered(sourced))
        if answered(sourced):
            summary["source_hit_rate_answered"] = rate("source_hit", answered(sourced))
    if sourced := with_value("evidence_hit"):
        summary["evidence_hit_rate"] = rate("evidence_hit", sourced)
    # Kopyalari da isabet sayan ek olcumler.
    if sourced := answered(with_value("source_hit_copy")):
        summary["source_hit_copy_rate_answered"] = rate("source_hit_copy", sourced)
    if sourced := with_value("evidence_hit_copy"):
        summary["evidence_hit_copy_rate"] = rate("evidence_hit_copy", sourced)
    summary["llm_unavailable"] = sum("llm_unavailable" in r["flags"] for r in rows)
    quota_kinds = Counter(r["quota_kind"] for r in rows if r.get("quota_kind"))
    if quota_kinds:
        summary["quota_kinds"] = dict(quota_kinds)  # kota hatasi alan sorular, sinirin turune gore
    return summary


def whole_number(text: str) -> int:
    """Tam sayi; "5" de "5.0" da kabul edilir. GitHub'in telefon uygulamasi workflow'daki sayi
    alanini "0.0" diye gonderiyor (26 Ara: K2 #8 bu yuzden hic soru sormadan durdu)."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"tam sayi degil: {text!r}") from None
    if not value.is_integer() or value < 0:
        raise argparse.ArgumentTypeError(f"0 ya da pozitif tam sayi olmali: {text!r}")
    return int(value)


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=whole_number, default=0)
    # gemma3:12b denendi: yanlis sayi/tarihleri kaciriyor (5 anlasmazliktan 3'unde qwen3.6 hakli, CHECKPOINT.md).
    parser.add_argument("--judge-model", default=settings.JUDGE_MODEL)
    parser.add_argument("--cases", help="Katman 3 dosyasi (turns/behavior bicimi); verilmezse golden set")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--answers-only", action="store_true", help="Yalniz cevaplari uret, hakemi calistirma")
    stage.add_argument("--judge-file", nargs="+", help="--answers-only ile uretilmis cevap dosyalarini sirayla hakeme ver (bot calismaz)")
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "reports"), help="Raporlarin yazilacagi klasor")
    parser.add_argument("--pace", type=float, default=float(os.environ.get("CHATBOT_EVAL_PACE_SECONDS", "4")),
                        help="Iki soru arasi en az saniye (Gemini dakikalik siniri icin; Ollama'da 0)")
    parser.add_argument("--retry-unavailable", type=int, default=2, help="Dil modeline ulasilamayan sorulari kac tur yeniden sor")
    parser.add_argument("--retry-wait", type=float, default=60, help="Yeniden sormadan once bekleme (sn)")
    parser.add_argument("--stop-after-quota", type=int, default=5,
                        help="Art arda bu kadar soru kota hatasi (HTTP 429) alirsa olcumu durdur (0 = durma)")
    parser.add_argument("--program", default="", help="Sorulari bu bolum seciliyken sor (or. bilgisayar_muhendisligi); "
                        "bos = bolum secilmemis, onceki olcumlerle karsilastirilabilir")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.judge_file and len(args.judge_file) > 1:
        # Toplu olcum: K2, K3 ve pilot tek komutla. Her dosya kendi raporunu yazar (<set>_eval_latest.json).
        missing = [path for path in args.judge_file if not Path(path).is_file()]
        if missing:
            parser.error(f"dosya bulunamadi: {', '.join(missing)}")
        common = ["--out-dir", str(out_dir), "--judge-model", args.judge_model, "--limit", str(args.limit)]
        return max(main(["--judge-file", path, *common]) for path in args.judge_file)
    if args.judge_file:
        data = json.loads(Path(args.judge_file[0]).read_text(encoding="utf-8"))
        rows, report_name = data["rows"], data["report_name"]
        program_scope = data.get("program_scope", "")
        search_setup = data.get("search_setup", {})
        rows = rows[: args.limit or None]
        bot_model = rows[0]["bot_model"] if rows else ""
        print(f"{len(rows)} cevap dosyadan okundu ({args.judge_file[0]}), cevap modeli: {bot_model}")
        if bot_model == args.judge_model:
            print("UYARI: hakem ile cevap modeli ayni; bu ikili dogrulama sayilmaz.")
    else:
        cases, report_name = load_eval_cases(args.cases)
        cases = cases[: args.limit or None]
        program_scope = args.program
        count_requests()
        bot = RAGChatbot()
        if program_scope:
            bot = bot.new_session(program_scope)  # canli arayuzdeki gibi bolum secili
        bot_model = bot.model_name
        search_setup = {"vector_backend": bot.vector_backend, "reranker": bool(settings.ENABLE_RERANKER)}
        print(f"Arama yolu: {search_setup['vector_backend']}, reranker {'acik' if search_setup['reranker'] else 'kapali'}")
        if not args.answers_only and bot_model == args.judge_model:
            print("UYARI: hakem ile cevap modeli ayni; bu ikili dogrulama sayilmaz.")
        # Iki asama: once tum cevaplar, sonra tum hakem kararlari. Modeller GPU'ya sigmadigi icin
        # her soruda bot/hakem arasinda gidip gelmek modeli her seferinde yeniden yukler (~4 dk/soru).
        partial = out_dir / f"{report_name}_eval_partial.jsonl"
        try:
            rows = collect_answers(
                bot, cases, partial, pace=args.pace, retries=args.retry_unavailable,
                retry_wait=args.retry_wait, stop_after_quota=args.stop_after_quota,
            )
        except QuotaExhausted as exc:
            print(f"HATA: {exc}", flush=True)
            step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
            if step_summary:  # GitHub Actions ozet sayfasinda da gorunsun
                with open(step_summary, "a", encoding="utf-8") as fh:
                    fh.write(f"### Olcum durduruldu\n\n{exc}\n")
            return 2
        if args.answers_only:
            answers = out_dir / f"{report_name}_answers.json"
            answers.write_text(
                json.dumps({"report_name": report_name, "bot_model": bot_model, "program_scope": program_scope, "search_setup": search_setup, "rows": rows}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            partial.unlink(missing_ok=True)
            print(f"{len(rows)} cevap yazildi: {answers}")
            return 0
        out = out_dir / f"{report_name}_eval_latest.json"
        out.write_text(json.dumps({"summary": "hakem bekleniyor", "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        # Hakem yuklenmeden once cevap modeli bosaltilir; ikisi birlikte 31 GB RAM'i asabiliyor.
        get_provider().unload(bot_model)

    out = out_dir / f"{report_name}_eval_latest.json"
    rows = judge_rows(rows, args.judge_model)
    # Ozet cikarilamazsa hakemin kararlari kaybolmasin (27 Ara: pilotun raporu bu yuzden yazilmadi).
    out.write_text(json.dumps({"summary": {"error": "ozet cikarilamadi"}, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = summarize(rows, bot_model, args.judge_model, program_scope, search_setup)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.judge_file:
        (out_dir / f"{report_name}_eval_partial.jsonl").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
