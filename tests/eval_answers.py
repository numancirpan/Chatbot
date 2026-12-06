"""Katman 2: uctan uca cevap kalitesi + ikinci modelle hakem (ikili dogrulama).

Her golden soru icin:
  1. Deterministik kontroller (kural): bos/kanitsiz cevap, yasak kapanis, Ingilizce satir.
  2. Hakem model (cevabi ureten modelden FARKLI): cevaptaki her iddia, LLM'e verilen
     kanitlarla destekleniyor mu ve soru gercekten cevaplanmis mi?

Ollama gerekir. Calistirma:
  python tests/eval_answers.py --limit 20
  python tests/eval_answers.py --judge-model qwen3.6:35b-a3b
Rapor: data/reports/answer_eval_latest.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.chatbot import NO_ANSWER_TEXT, SCOPE_CLARIFICATION_TEXT, RAGChatbot, normalize_text  # noqa: E402
from tests.test_retrieval import load_cases  # noqa: E402

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
FORBIDDEN = ["saygilarimla", "saygilarimizla", "according", "please", "however"]

JUDGE_PROMPT = """Bir universite chatbot cevabini denetliyorsun. Yalnizca asagidaki KANITLARA bak.
Kendi bilgini KULLANMA.

SORU: {question}

KANITLAR:
{evidence}

CEVAP:
{answer}

Degerlendir:
- grounded: Cevaptaki her olgusal iddia (sayi, tarih, sure, kosul, yer, islem adimi) kanitlarda
  acikca geciyor mu? Kanitta olmayan tek bir somut iddia varsa false. Cevap "bilgi bulunamadi"
  diyorsa true.
- answers_question: Cevap sorunun sordugu seyi dogrudan yanitliyor mu? "Bilgi bulunamadi" ise false.
- unsupported: Kanitta olmayan iddialarin kisa listesi (yoksa bos liste).
"""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "grounded": {"type": "boolean"},
        "answers_question": {"type": "boolean"},
        "unsupported": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["grounded", "answers_question", "unsupported"],
}


def deterministic_flags(answer: str) -> list:
    normalized = normalize_text(answer)
    flags = []
    if normalize_text(NO_ANSWER_TEXT) in normalized:
        flags.append("no_answer")
    # Bolume gore degisen konularda geri soru sormak hata degil; ayri sayilir.
    if normalize_text(SCOPE_CLARIFICATION_TEXT)[:40] in normalized:
        flags.append("clarification")
    if len(normalized) < 30:
        flags.append("too_short")
    flags += [f"forbidden:{term}" for term in FORBIDDEN if term in normalized]
    return flags


def judge(model: str, question: str, evidence: str, answer: str) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": JUDGE_PROMPT.format(question=question, evidence=evidence, answer=answer)}],
        "format": JUDGE_SCHEMA,
        "stream": False,
        "think": False,
        "options": {"temperature": 0},
    }
    response = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=600)
    response.raise_for_status()
    return json.loads(response.json()["message"]["content"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--judge-model", default="qwen3.6:35b-a3b")
    args = parser.parse_args()

    bot = RAGChatbot()
    if bot.model_name == args.judge_model:
        print("UYARI: hakem ile cevap modeli ayni; bu ikili dogrulama sayilmaz.")
    cases = load_cases()[: args.limit or None]
    # Iki asama: once tum cevaplar, sonra tum hakem kararlari. Modeller GPU'ya sigmadigi icin
    # her soruda bot/hakem arasinda gidip gelmek modeli her seferinde yeniden yukler (~4 dk/soru).
    rows = []
    for n, case in enumerate(cases, 1):
        bot.clear_memory()
        started = time.time()
        result = bot.chat(case["query"])
        rows.append({
            "id": case["id"],
            "question": case["query"],
            "answer": result["cevap"],
            "evidence": bot._format_evidence_text(bot.last_answer_context),
            "flags": deterministic_flags(result["cevap"]),
            "source_hit": case["source_url"] in [s.get("url") for s in result["kaynaklar"]],
            "answer_seconds": round(time.time() - started, 1),
        })
        print(f"[cevap {n}/{len(cases)}] {case['id']} {rows[-1]['answer_seconds']}s", flush=True)

    for n, row in enumerate(rows, 1):
        row.update(judge(args.judge_model, row["question"], row["evidence"], row["answer"]))
        mark = "OK " if row["grounded"] and row["answers_question"] and not row["flags"] else "BAD"
        print(f"[hakem {n}/{len(rows)}] {mark} {row['id']} grounded={row['grounded']} answers={row['answers_question']} flags={row['flags']}", flush=True)

    total = len(rows)
    summary = {
        "n": total,
        "bot_model": bot.model_name,
        "judge_model": args.judge_model,
        "grounded_rate": sum(r["grounded"] for r in rows) / total,
        "answered_rate": sum(r["answers_question"] for r in rows) / total,
        # Ikili dogrulama: kural katmani temiz VE hakem hem dayanakli hem cevapli diyor.
        "double_verified_rate": sum(r["grounded"] and r["answers_question"] and not r["flags"] for r in rows) / total,
        "clean_rate": sum(not r["flags"] for r in rows) / total,
        "clarification_rate": sum("clarification" in r["flags"] for r in rows) / total,
        "source_hit_rate": sum(r["source_hit"] for r in rows) / total,
    }
    out = ROOT / "data" / "reports" / "answer_eval_latest.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
