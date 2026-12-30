"""Ders kodu baska bolumun dersiyse bot bunu soyler (28 Aralik olcumu). Modelsiz, yalniz kelime aramasi."""
import json
import re
from pathlib import Path

import pytest

from core.bolumler import in_preparation
from core.intents import COURSE_CODE_SCOPES, PROGRAM_SCOPE_LABELS, course_codes, infer_course_code_scope, infer_query_scope

ROOT = Path(__file__).resolve().parents[1]
BM, MM = "bilgisayar_muhendisligi", "makine_muhendisligi"


@pytest.fixture(scope="module")
def engine():
    import core.chatbot as chatbot

    patch = pytest.MonkeyPatch()
    patch.setattr(chatbot, "ENABLE_RERANKER", False)
    patch.setattr(chatbot.RAGChatbot, "_read_vector_store_count", lambda self: 0)
    yield chatbot.RAGChatbot()
    patch.undo()


@pytest.mark.parametrize(
    "question, scope",
    [
        ("BM210 kaç kredi?", BM),
        ("ce 209 zorunlu mu", BM),
        ("mm-314 kaç AKTS", MM),
        ("MAT101 kaç AKTS?", ""),  # ortak ders kodu bolum soylemez
        ("BMM210 kaç kredi?", "biyomedikal_muhendisligi"),  # Biyomedikal'in kodu BM sayilmaz
        ("cm 210 kağıt", ""),
        ("BM229 yerine MM232 sayılır mı?", ""),  # iki bolum birden: secilen bolum gecerli kalir
    ],
)
def test_ders_kodundan_bolum(question, scope):
    assert infer_course_code_scope(question) == scope


@pytest.mark.parametrize("own, question, code, other", [
    (MM, "BM210 sınavı ne zaman?", "BM210", "Bilgisayar Mühendisliği"),
    (BM, "MM314 kaç AKTS?", "MM314", "Makine Mühendisliği"),
])
def test_baska_bolumun_kodu_istemde_sahibiyle_yazar(engine, own, question, code, other):
    rule = engine.new_session(own)._scope_rule(question)
    assert f"{code} {other} bölümünün ders kodudur" in rule and f"{other} kuralı olarak yaz" in rule


@pytest.mark.parametrize("own, question", [(BM, "BM210 sınavı ne zaman?"), (MM, "BM229 yerine MM232 sayılır mı?")])
def test_kendi_kodunda_kural_degismez(engine, own, question):
    rule = engine.new_session(own)._scope_rule(question)
    assert "Öğrencinin bölümü" in rule and "ders kodudur" not in rule


def test_bolum_adi_gecince_kod_kurali_eklenmez(engine):
    assert "ders kodudur" not in engine.new_session(MM)._scope_rule("Bilgisayar Mühendisliği stajı kaç gün?")


def test_baska_bolumun_kodunda_o_bolumun_belgeleri_gelir(engine):
    results = engine.new_session(MM).hybrid_search("BM210 hangi gün?")
    assert any("Bilgisayar Mühendisliği" in chunk["source_title"] for chunk in results[:5])


def test_kod_on_ekleri_verideki_ders_planlariyla_ayni():
    """Baska bir bolumun ders planinda bu on ekler gorunurse esleme yanlis demektir."""
    chunks = json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))
    # Bolumler planini farkli adla yayimliyor; cift anadal planlari iki bolumun kodunu birlikte tasir
    plans = [c for c in chunks if re.search("Ders Planı|Eğitim Planı|Öğretim Planı|Müfredat", c["source_title"]) and "Çift Anadal" not in c["source_title"]]
    for prefix, scope in COURSE_CODE_SCOPES.items():
        titles = {c["source_title"] for c in plans if re.search(rf"\b{prefix}\d{{3}}\b", c["content"])}
        assert all(title.startswith(PROGRAM_SCOPE_LABELS[scope]) for title in titles), (prefix, titles)
        assert titles or in_preparation(scope), prefix  # plani henuz cekilmemis bolum


def test_olcum_sorulari_etkilenmez():
    """Golden ve heldout'ta bolum adi olmadan yazilmis ders kodu yok: K1, K2 ve K3'un aramasi ve istemi ayni kalir."""
    for name in ("golden", "heldout"):
        data = json.loads((ROOT / "data" / f"{name}_questions.json").read_text(encoding="utf-8"))
        for case in data if isinstance(data, list) else data["cases"]:
            for text in [case.get("query", ""), *case.get("query_variants", []), *case.get("turns", [])]:
                assert not course_codes(text) or infer_query_scope(text), text
