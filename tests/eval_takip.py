"""Takip sorusu testi: data/takip_questions.json zincirlerini canlidaki gibi tek sohbette sorar.

Her zincir bir kez, bastan sona ayni sohbette sorulur; her takip botun kendi onceki cevabini gorur.
Cikti, tests/eval_answers.py --answers-only dosyasiyla ayni bicimdedir (her tur bir satir), bu yuzden
hakem ayni komutla calisir:

    python tests/eval_takip.py --program bilgisayar_muhendisligi
    python tests/eval_answers.py --judge-file data/reports/takip_answers.json

Beklenen cevaplar ("beklenen", "kabul_edilenler", "kaynak") yalniz satira cevap anahtari olarak yazilir;
bot ve arama bu dosyayi okumaz, istemlere girmez. Hakem bugun beklenen cevabi kullanmiyor (kanita
dayanma ve davranisa bakiyor); karsilastirma okuyan kisi ya da sonraki bir hakem degisikligi icindir.

Istek sayisi: zincirin ilk sorusu 1, her takip 2 Gemini istegi (takibi tam soruya cevirme + cevap;
ceviri ayari kapaliysa 1). 5 zincir, 24 soru: 5 + 19 x 2 = 43 istek.

Hiz: --pace istek basina saniyedir; takipte iki istek oldugu icin bekleme iki katidir (varsayilan 4,5 sn,
takipte 9 sn: dakikada en cok ~13 istek). Ucretsiz katmanin siniri dakikada 15 ve canli bot ayni kotayi
kullanir. core/llm.py'deki surec ici sinir (CHATBOT_LLM_RPM, varsayilan 12) ayrica korur.
"""

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import settings  # noqa: E402
from core.chatbot import RAGChatbot  # noqa: E402
from tests.eval_answers import deterministic_flags  # noqa: E402

CASES_PATH = ROOT / "data" / "takip_questions.json"


def load_chains(path: Path = CASES_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def requests_for_turn(n: int) -> int:
    """Bu turun Gemini istegi sayisi: ilk soru 1, takip (tam soruya cevirme acikken) 2."""
    # #119 oncesinde ayar yok: takip de tek istek.
    return 2 if n > 1 and getattr(settings, "FOLLOW_UP_REWRITE", False) else 1


def ask_chain(bot, chain: dict, behavior_text: str, pace: float = 0.0) -> list:
    """Zinciri tek sohbette sorar; her tur icin bir satir doner. pace: istek basina en az saniye."""
    bot.clear_memory()
    rows = []
    asked = []
    for n, turn in enumerate(chain["turns"], 1):
        started = time.time()
        asked.append(turn["soru"])
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            result = bot.chat(turn["soru"])
        warnings = [line for line in printed.getvalue().splitlines() if line.startswith("UYARI:")]
        row = {
            "id": f"{chain['id']}_{n}",
            "category": chain["category"],
            "behavior": "answer",
            "behavior_text": behavior_text,
            "turns": list(asked),
            "question": turn["soru"],
            "answer": result["cevap"],
            "evidence": bot._format_evidence_text(bot.last_answer_context),
            "flags": deterministic_flags(result["cevap"]),
            "source_hit": None,
            "evidence_hit": None,
            "source_hit_copy": None,
            "evidence_hit_copy": None,
            "answer_seconds": round(time.time() - started, 1),
            "bot_model": bot.model_name,
            # Cevap anahtari: yalniz rapora yazilir, bota gitmez.
            "beklenen": turn["beklenen"],
            "kabul_edilenler": turn.get("kabul_edilenler", []),
            "kaynak": turn["kaynak"],
        }
        if warnings:
            row["llm_error"] = warnings[-1][len("UYARI:"):].strip()
        if getattr(bot, "last_status", "") == "kota":
            row["quota_kind"] = getattr(bot, "last_quota_kind", "") or "bilinmiyor"
        rows.append(row)
        print(f"[takip] {row['id']} {row['answer_seconds']}s", flush=True)
        time.sleep(max(0.0, pace * requests_for_turn(n) - (time.time() - started)))
    return rows


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default=str(CASES_PATH))
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "reports"))
    parser.add_argument("--program", default="", help="Bolum secili sor (or. bilgisayar_muhendisligi)")
    parser.add_argument("--pace", type=float, default=4.5,
                        help="Istek basina en az saniye; takipte (2 istek) iki kati beklenir (Gemini dakikalik siniri)")
    args = parser.parse_args(argv)

    data = load_chains(Path(args.cases))
    behavior_text = data["behaviors"]["answer"]
    bot = RAGChatbot()
    if args.program:
        bot = bot.new_session(args.program)
    rows = []
    for chain in data["chains"]:
        rows.extend(ask_chain(bot, chain, behavior_text, pace=args.pace))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "takip_answers.json"
    search_setup = {"vector_backend": bot.vector_backend, "reranker": bool(settings.ENABLE_RERANKER)}
    out.write_text(
        json.dumps(
            {"report_name": "takip", "bot_model": bot.model_name, "program_scope": args.program,
             "search_setup": search_setup, "rows": rows},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    print(f"{len(rows)} cevap yazildi: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
