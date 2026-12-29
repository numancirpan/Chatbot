"""Ekran testi icin gercek API: arama, kanit, alinti dogrulama, oneri ve kayitlar gercek; yalniz dil modeli sahte.

Sahte model kanitlardan soruya en yakin cumleleri aynen kopyalar. Aga cikmaz, Gemini'ye istek gitmez.
"""
import json, os, re, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
tmp = tempfile.mkdtemp()
os.environ.update(
    LLM_PROVIDER="stub", CHATBOT_ENABLE_RERANKER="0", CHATBOT_ADMIN_PASSWORD="ekran-testi-12",
    CHATBOT_FEEDBACK_DB=f"{tmp}/f.db", CHATBOT_QUESTION_DB=f"{tmp}/q.db", CHATBOT_TRANSLATE_ENGLISH="0",
)
import core.chatbot as chatbot
from core.llm import LLMError, StubProvider

chatbot.ENABLE_RERANKER = False
chatbot.RAGChatbot._read_vector_store_count = lambda self: 0


def words(text):
    return {w[:5] for w in re.findall(r"\w{3,}", text.replace("İ", "i").lower())}


class Copying(StubProvider):
    def generate_json(self, model, prompt, schema, *, options=None, timeout=None, chat=False):
        if "cevap" not in schema.get("properties", {}):
            raise LLMError("yalniz cevap yazilir")  # takip sorusunda kelime kurallari calisir
        question = prompt.rsplit("Öğrenci Sorusu: ", 1)[1]
        evidence = prompt.split("\nKANITLAR:\n", 1)[1].rsplit("Öğrenci Sorusu: ", 1)[0]
        if re.search("yemekhane|cafeteria|otobüs", question, re.I):
            return json.dumps({"alinti": [], "cevap": "yok"})
        found = []
        for number, block in re.findall(r"\[Kaynak (\d+)\] ([\s\S]*?)(?=\n\[Kaynak \d+\] |\Z)", evidence):
            sentences = [s.strip() for s in re.split(r"(?<=[.;])\s+|\n", block.split("\n", 2)[-1]) if 40 < len(s.strip()) < 260]
            if sentences:
                best = max(sentences, key=lambda s: len(words(s) & words(question)))
                found.append((len(words(best) & words(question)), best, number))
        top = sorted(found, key=lambda f: -f[0])[:2]
        return json.dumps(
            {"alinti": [f"{s} [Kaynak {n}]" for _, s, n in top], "cevap": " ".join(f"{s} [Kaynak {n}]" for _, s, n in top)},
            ensure_ascii=False,
        )

    def stream_json(self, model, prompt, schema, *, options=None, timeout=None):
        text = self.generate_json(model, prompt, schema)
        for start in range(0, len(text), 12):
            time.sleep(0.005)
            yield text[start : start + 12]


provider = Copying()
chatbot.get_provider = lambda: provider

if __name__ == "__main__":
    import uvicorn
    import api

    api.get_engine()
    uvicorn.run(api.app, port=8000, log_level="warning")
