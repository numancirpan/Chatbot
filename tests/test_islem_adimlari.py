"""Islem sorularinda kosul, son birim ve surenin dayanagi istemde istenir (28 Aralik pilotu). Modelsiz."""
import pytest


@pytest.fixture(scope="module")
def engine():
    import core.chatbot as chatbot

    patch = pytest.MonkeyPatch()
    patch.setattr(chatbot, "ENABLE_RERANKER", False)
    patch.setattr(chatbot.RAGChatbot, "_read_vector_store_count", lambda self: 0)
    yield chatbot.RAGChatbot()
    patch.undo()


def _instructions(fake_llm):
    return fake_llm[-1]["prompt"].split("KANITLAR:")[0]


@pytest.mark.parametrize("scope", ["", "bilgisayar_muhendisligi", "makine_muhendisligi"])
def test_islem_kurali_her_bolumde_var(engine, fake_llm, scope):
    engine.new_session(scope).chat("Kayıt dondurma başvurusunu nereye yaparım?")
    rules = _instructions(fake_llm)
    assert "aynı kanıttaki komşu cümle söylüyorsa onu da al" in rules
    assert "sonunda hangi birime ya da kurula ulaştığını" in rules
    assert "yazmıyorsa tahmin etme" in rules


def test_fakulte_suresi_belgenin_adiyla_istenir(engine):
    rule = engine.new_session("bilgisayar_muhendisligi")._scope_rule("Dönem içi staj süresi ne kadar?")
    assert "cümleye belgenin adıyla başla" in rule
