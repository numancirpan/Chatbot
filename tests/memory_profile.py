"""Hafif aramanin bellek dokumu: hangi adim ne kadar RAM tutuyor (Linux, /proc ile).

Her ayar ayri bir surecte olculur, boylece birinin bellegi digerine karismaz.
  python tests/memory_profile.py            # GitHub Actions ozeti icin Markdown tablo yazar
Gereken dosyalar: python pipeline/build_vectors.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUERIES = [
    "Staj başvurusu nasıl yapılır?",
    "Bütünleme sınavına kimler girebilir?",
    "Kayıt dondurma için ne gerekir?",
    "Çift anadal için not ortalaması kaç olmalı?",
    "Yaz okulunda en fazla kaç AKTS ders alınabilir?",
]

CHILD = r"""
import json, os, sys, time
sys.path.insert(0, ROOT)
def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
steps = [("python", rss())]
import numpy, onnxruntime, tokenizers, fastapi  # noqa
steps.append(("kutuphaneler", rss()))
from core.chatbot import RAGChatbot
bot = RAGChatbot()
steps.append(("parcalar + BM25", rss()))
bot._get_vector_store()
steps.append(("ONNX modeli + vektorler", rss()))
started = time.time()
for q in QUERIES:
    bot.hybrid_search(q, k=5)
elapsed = (time.time() - started) / len(QUERIES)
steps.append(("5 aramadan sonra", rss()))
steps.append(("model dosyasi: " + os.path.basename(bot.vector_store.encoder.model_path), 0))
print(json.dumps({"steps": steps, "ms_per_search": elapsed * 1000}))
"""

CONFIGS = [
    ("ONNX dosyasi", {"CHATBOT_ONNX_FORMAT": "onnx"}),
    ("ONNX, on paketleme kapali", {"CHATBOT_ONNX_FORMAT": "onnx", "CHATBOT_ONNX_PREPACKING": "0"}),
    ("ORT bicimi", {"CHATBOT_ONNX_FORMAT": "auto"}),
    ("ORT, on paketleme kapali", {"CHATBOT_ONNX_FORMAT": "auto", "CHATBOT_ONNX_PREPACKING": "0"}),
    ("ORT, on paketleme kapali, 1 is parcacigi", {"CHATBOT_ONNX_FORMAT": "auto", "CHATBOT_ONNX_PREPACKING": "0", "CHATBOT_ONNX_THREADS": "1"}),
]


def run(env_extra: dict) -> dict:
    env = dict(os.environ, CHATBOT_VECTOR_BACKEND="light", CHATBOT_ENABLE_RERANKER="0", LLM_PROVIDER="stub", **env_extra)
    code = f"ROOT = {ROOT_DIR!r}\nQUERIES = {QUERIES!r}\n" + CHILD
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def main() -> None:
    results = [(name, run(extra)) for name, extra in CONFIGS]
    step_names = [name for name, _ in results[0][1]["steps"]]
    print("### Bellek dokumu (hafif arama, MB)\n")
    print("| adim | " + " | ".join(name for name, _ in results) + " |")
    print("| --- |" + " --- |" * len(results))
    for index, step in enumerate(step_names[:-1]):
        print(f"| {step} | " + " | ".join(f"{r['steps'][index][1]:.0f}" for _, r in results) + " |")
    print("| model dosyasi | " + " | ".join(r["steps"][-1][0].split(": ")[1] for _, r in results) + " |")
    print("| arama basina sure (ms) | " + " | ".join(f"{r['ms_per_search']:.0f}" for _, r in results) + " |")


if __name__ == "__main__":
    main()
