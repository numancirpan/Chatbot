"""Arama örnek raporu: birkaç gündelik soruda aramanın getirdiği ilk parçaları Markdown tablo olarak yazar.

Katman 1 bir oran verir (hit@5); bu rapor ise "hangi parça geldi, başlığı ne, içinde ne yazıyor"
sorusunu cevaplar. Veri ya da arama değiştiğinde PR'ın özet sayfasında önce/sonra karşılaştırılır.
Model ve ChromaDB gerekir (GitHub Actions'taki retrieval işi). Kullanım:
    python tests/probe_retrieval.py [soru_dosyasi.json] [k]
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.chatbot import RAGChatbot  # noqa: E402


def cell(text: str, limit: int) -> str:
    text = " ".join(str(text).split()).replace("|", "/")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else ROOT / "data" / "probe_questions.json"
    k = int(argv[2]) if len(argv) > 2 else 3
    questions = json.loads(path.read_text(encoding="utf-8"))["questions"]
    bot = RAGChatbot()
    print("### Arama örnekleri\n")
    for question in questions:
        bot.clear_memory()
        print(f"**{question}**\n")
        print("| # | Başlık | Sayfa | Parçanın başı |")
        print("| --- | --- | --- | --- |")
        for rank, chunk in enumerate(bot.hybrid_search(question, k=k)[:k], start=1):
            url = chunk.get("source_url", "")
            page = url.rstrip("/").rsplit("/", 1)[-1]
            print(f"| {rank} | {cell(chunk.get('source_title', ''), 60)} | {cell(page, 40)} | {cell(chunk.get('content', ''), 140)} |")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
