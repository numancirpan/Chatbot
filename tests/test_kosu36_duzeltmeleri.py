"""31 Aralik testinde cikan yanlislarin genel duzeltmeleri. Ornekler testteki sorular degil, yeni yazildi."""
import datetime
import json
import re

import pytest

import core.chatbot as chatbot
from core.bolum_sayfasi import add_department_page, department_page_index
from core.prompts import asks_yes_no, today_text
from core.takvim import newest_calendar_indexes, promote_calendar_rows


@pytest.fixture(scope="module")
def shared():
    from tests.test_uluslararasi_hedef import _bm25_bot

    return _bm25_bot()


def _chunk(title, content):
    return {"chunk_id": content[:20], "source_title": title, "source_url": f"https://x/{content[:8]}", "content": content}


# --- takvim: soru donemi soyluyorsa oteki donemin satiri one alinmaz ---

@pytest.mark.parametrize("query, row", [
    ("Staj dersim de kalmıştı, güz için çift ders sınavına ne zaman başvururum?", "2.02.2027 – 3.02.2027: Tek/Çift Ders Sınavları (Güz) Başvuruları"),
    ("Baharda tek ders sınavına ne zaman başvurulur, stajım bitti?", "6.07.2027 – 9.07.2027: Tek/Çift Ders Sınavları (Bahar) Başvuruları"),
    ("Yaz okulu sonunda staj ve tek ders sınavı başvurusu ne zaman?", "31.08.2027 – 1.09.2027: Tek/Çift Ders Sınavları (Yaz Okulu ve Staj sonu) Başvuruları"),
])
def test_takvimde_sorulan_donemin_satiri_gelir(shared, query, row):
    calendar = newest_calendar_indexes(shared.chunks)
    others = [i for i in range(300) if i not in calendar][:40]
    ranked = promote_calendar_rows(others, shared.chunks, query, shared.bm25_search.bm25, 20, calendar)
    chosen = " ".join(" ".join(shared.chunks[i]["content"].split()) for i in ranked[:20] if i in calendar)
    assert row in chosen


def test_donem_soylenmeyen_soruda_butun_satirlar_sayilir():
    from core.takvim import asked_term_words

    assert asked_term_words("Tek ders sınavına ne zaman başvurulur?") == set()
    assert asked_term_words("Güz ve bahar ders kayıtları ne zaman?") == set()
    assert asked_term_words("Yazılı sınav ne zaman?") == set()
    assert asked_term_words("Yaz okulu kaydı ne zaman?") == {"yaz"}


@pytest.mark.parametrize("query, expected", [
    ("Şubatta kaydımı yenilesem geç kalmış olur muyum?", True),
    ("Ders eklemenin süresi geçti mi?", True),
    ("Geçen dönemki dersim sayılır mı?", False),
])
def test_gec_kalma_sorusu_tarih_sorusudur(query, expected):
    from core.takvim import asks_date

    assert asks_date(query) is expected


# --- bolumun tanitim sayfasi ---

PAGES = [
    _chunk("Yaz Okulu Yönergesi", "Bölüm başkanlığı derslerin dallarını belirler."),
    _chunk("Örnek Mühendisliği - Bölüm Hakkında", "Bölümümüz 2011 yılında kuruldu. Üç laboratuvarı vardır."),
    _chunk("Başka Bölümü - Bölüm Hakkında", "Beş laboratuvarı ve bir atölyesi vardır."),
]


@pytest.mark.parametrize("query, index", [
    ("Bölümde kaç laboratuvar var?", 1),
    ("Bölümümüzün laboratuvarları neler?", 1),
    ("Örnek Mühendisliği bölümü hangi yıl kuruldu?", 1),
    ("Bölümde kaç atölye var?", None),       # yalniz baska bolumun sayfasinda gecer
    ("Kaç laboratuvar var?", None),          # bolum sorulmuyor
    ("Bölüm hakkında bilgi", None),          # sayfada gecmeyen kelime
])
def test_tanitim_sayfasi_yalniz_soruyu_tasiyorsa_gelir(query, index):
    assert department_page_index(query, "Örnek Mühendisliği", PAGES) == index


def test_tanitim_sayfasi_hicbir_belgeyi_elemez():
    assert add_department_page([5, 6, 7, 8], 9, 3) == [5, 6, 9, 7, 8]
    assert add_department_page([5, 9, 7], 9, 3) == [5, 9, 7]
    assert add_department_page([5, 6, 7], None, 3) == [5, 6, 7]


def test_gercek_veride_bolum_sayfasi_kanita_girer(shared):
    found = shared.new_session("mekatronik_muhendisligi").hybrid_search("Bölümümüz hangi yıl kuruldu?", k=20)
    assert any(chunk["source_title"] == "Mekatronik Mühendisliği - Bölüm Hakkında" for chunk in found)


# --- tablodaki yuzdeler ---

@pytest.mark.parametrize("line, noise", [("% 40", False), ("%25", False), ("12,5 %", False), ("40", True), ("% ", True), ("3", True)])
def test_yuzde_satiri_sayfa_numarasi_sanilmaz(line, noise):
    from pipeline.smart_chunker import is_noise_line

    assert is_noise_line(line) is noise


def test_not_agirliklari_parcalarda_var(shared):
    text = " ".join(c["content"] for c in shared.chunks if "nlisans Uygulamalı Eğitimler Yönergesi" in c["source_title"])
    assert re.search(r"Ödev %\s?\d{2}", text) and re.search(r"Ara Sınav %\s?\d{2}", text)


# --- cevap kurallari ---

def test_bugunun_tarihi_turkiye_saatiyle():
    utc = datetime.timezone.utc
    assert today_text(datetime.datetime(2026, 12, 31, 20, 59, tzinfo=utc)) == "31 Aralık 2026"
    assert today_text(datetime.datetime(2026, 12, 31, 21, 0, tzinfo=utc)) == "1 Ocak 2027"


@pytest.fixture
def prompt_for(monkeypatch, shared):
    def run(scope, query):
        seen = []

        class Provider:
            name = "fake"

            def generate_json(self, model, prompt, schema, *, options=None, timeout=None, chat=False):
                seen.append(prompt)
                return json.dumps({"alinti": ["x [Kaynak 1]"], "cevap": "x [Kaynak 1]"})

        monkeypatch.setattr(chatbot, "get_provider", lambda: Provider())
        bot = shared.new_session(scope)
        bot.generate_response(query, bot.hybrid_search(query, k=5))
        return seen[-1]

    return run


def test_istemde_bugunun_tarihi_ve_yeni_kurallar_var(prompt_for):
    prompt = prompt_for("cevre_muhendisligi", "Yaz stajı için sigorta girişim ne zaman yapılıyor?")
    assert f"Bugün {today_text()}." in prompt
    assert "ilk cümlede kanıttakinin ne olduğunu söyle" in prompt  # sorudaki yanlis varsayim
    assert '"Not:" satırı' in prompt                               # sinirlayan not
    assert "önce Çevre Mühendisliği, sonra bağlı olduğu fakülte" in prompt  # celisen belgeler


@pytest.mark.parametrize("question, expected", [
    ("Kütüphaneye staj günü girebilir miyim?", True),
    ("Yurt başvurusu ücretli mi?", True),
    ("Dersi bırakınca notum silinir mi", True),
    ("Can I change my advisor?", True),
    ("Yemekhane kaçta açılıyor?", False),
    ("Başvuru ne zaman, yazın mı?", False),
    ("Mimar odasına üyelik nasıl olur?", False),
    ("When is the graduation ceremony?", False),
])
def test_evet_hayir_sorusu_taninir(question, expected):
    assert asks_yes_no(question) is expected


def test_evet_hayir_hatirlatmasi_sorunun_ustunde(prompt_for):
    prompt = prompt_for("cevre_muhendisligi", "Yaz stajını iki ayrı firmada yapabilir miyim?")
    assert "Bu bir evet/hayır sorusu." in prompt[-600:]
    assert "Bu bir evet/hayır sorusu." not in prompt_for("cevre_muhendisligi", "Yaz stajı kaç gün?")


def test_iki_bolumlu_soruda_ucuncu_bolum_cevap_sayilmaz(prompt_for):
    prompt = prompt_for("cevre_muhendisligi", "İnşaat Mühendisliği ile yandal yapabilir miyim?")
    assert "Çevre Mühendisliği ile İnşaat Mühendisliği arasındaki belge cevaplar" in prompt


def test_kurallarda_test_sorularinin_cevabi_yok():
    """Kurallar genel: pilot sorularinin konusu ve cevabi isteme yazilmaz."""
    source = open(chatbot.__file__, encoding="utf-8").read()
    for text in ("anabilim", "Ticaret ve Finansman", "14 Aralık", "kargo"):
        assert text not in source
