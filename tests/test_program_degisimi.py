"""Yenilenen sinav programi ve mevzuat: bulma (core/program_degisimi.py), sorma (pipeline/degisim_bildir.py),
bot uyarisi (core/duyuru_arama.py). Ag ve model yok."""

import json
from datetime import date
from types import SimpleNamespace

import pytest

from core.chatbot import RAGChatbot
from core.duyuru_arama import AnnouncementSearch
from core.etiketler import DocumentLabel, document_key
from core.program_degisimi import Program, program_changes, program_of
from pipeline import degisim_bildir
from pipeline.veri_istegi import read_request
from tests.test_sinav_programi import EEM_TABLE, write_chunks_without

TODAY = date(2026, 12, 30)
MM = "makine_muhendisligi"
OLD, NEW, OTHER = (f"{n}" * 8 + "-1111-1111-1111-111111111111" for n in "abc")


def label(title, unit=MM):
    return DocumentLabel(title, frozenset({"lisans"}), frozenset({unit}), "ders_sinav_programi", "test")


LABELS = SimpleNamespace(documents={f"belge:{OLD}": label("Makine Mühendisliği - 2026-2027 Güz Final Sınav Programı")})


def item(title="2026-2027 Güz Dönemi Final Sınav Programı", files=(NEW,), updated="2026-12-28", seen="2026-12-30T03:17:00+00:00"):
    return {"kod": "11a3", "adres": "https://mm.mf.duzce.edu.tr/duyuru/11a3/x", "baslik": title, "yayin": "2026-12-21",
            "guncelleme": updated, "metin": "", "ilk_gorulme": seen,
            "ekler": [{"ad": "TIKLAYINIZ", "adres": f"https://content.duzce.edu.tr/file/{guid}"} for guid in files]}


def data(*items):
    return {"siteler": [{"site": "mm.mf.duzce.edu.tr", "ad": "Makine Mühendisliği", "bolumler": [MM], "duyurular": list(items)}]}


@pytest.mark.parametrize("title, expected", [
    ("2026-27 Güz Final Sınav Programı", Program("final", "26 27", "guz")),
    ("2026-2027 Güz Dönem Sonu Sınav Programı (Güncel 28.12.2026 14:00)", Program("final", "26 27", "guz")),
    ("MAKİNE MÜHENDİSLİĞİ GÜZ DÖNEMİ ARA SINAV PROGRAMI", Program("ara sınav", "", "guz")),
    ("2026-2027 Güz Dönemi Haftalık Ders Programı", Program("ders", "26 27", "guz")),
    ("2026-2027 Güz Yarıyılı Çevre Mühendisliği ABD Final Sınav Programı", None),
    ("2025-2026 Yaz Dönemi Final Mazeret Sınav Programı", None),
    ("2025-26 Tek Çift Sınav Programı", None),
    ("Final Sınavında Dikkat Edilecekler", None),
])
def test_baslikdan_program_turu(title, expected):
    assert program_of(title) == expected


def test_baska_dosya_yayimlanmissa_degisikliktir():
    (change,) = program_changes(data(item()), LABELS, TODAY)
    assert (change.old, change.new, change.kind, change.same_file) == (frozenset({OLD}), (NEW,), "final", False)


def test_ayni_dosya_degisiklik_degildir_sayfa_sonradan_yenilenirse_sorulur():
    assert program_changes(data(item(files=[OLD, OTHER])), LABELS, TODAY) == []
    (change,) = program_changes(data(item(files=[OLD], updated="2027-01-02")), LABELS, date(2027, 1, 3))
    assert change.same_file and change.key == "mm.mf.duzce.edu.tr/11a3:2027-01-02"


def test_yalniz_en_yeni_duyuruya_bakilir():
    older = item("2026-2027 Güz Final Sınav Programı", files=[NEW], updated="2026-12-21")
    assert program_changes(data(item(files=[OLD]), older), LABELS, TODAY) == []


def test_veride_olmayan_program_yalniz_guncelse_sorulur():
    assert program_changes(data(item("2026-2027 Güz Ara Sınav Programı", updated="2026-12-29")), LABELS, TODAY)
    old = dict(item("2026-2027 Güz Ara Sınav Programı", updated="2026-11-06"), yayin="2026-10-27")
    assert program_changes(data(old), LABELS, TODAY) == []


def test_veride_yokken_sorulan_program_eski_dosyayla_eklenince_yeniden_sorulur():
    (missing,) = program_changes(data(item()), SimpleNamespace(documents={}), TODAY)
    (outdated,) = program_changes(data(item()), LABELS, TODAY)
    assert missing.key != outdated.key


# --- mevzuat ---

ROW = '<li><a href="https://content.duzce.edu.tr/file/{0}">{1}</a> {2}</li>'


def test_mevzuat_satirlari_ve_degisiklikler():
    before = degisim_bildir.parse_legislation("<ul>" + ROW.format(OLD, "Staj Yönergesi", "2024/10") + ROW.format(OTHER, "Eski Yönerge", "") + "</ul>")
    now = degisim_bildir.parse_legislation("<ul>" + ROW.format(OLD, "Staj Yönergesi", "2026/144") + ROW.format(NEW, "ÇAP Yönergesi", "") + "</ul>")
    assert before[OLD] == "Staj Yönergesi 2024/10"
    assert degisim_bildir.legislation_changes(before, now) == [
        ("yeni", NEW, "ÇAP Yönergesi"), ("metni değişti", OLD, "Staj Yönergesi 2026/144"), ("listeden çıktı", OTHER, "Eski Yönerge"),
    ]
    assert degisim_bildir.legislation_changes({}, now) == []


def test_iki_belgeli_satirda_her_belge_kendi_adini_alir():
    html = f'<p><a href="/x">x</a><a href="https://content.duzce.edu.tr/file/{OLD}">Bir</a> <a href="https://content.duzce.edu.tr/file/{NEW}">İki</a></p>'
    assert degisim_bildir.parse_legislation(html) == {OLD: "Bir", NEW: "İki"}


# --- soru ve istek ---

@pytest.fixture
def run(tmp_path, monkeypatch):
    listing = {"bolumler": {MM: {"ad": "Makine Mühendisliği", "fakulte": "muhendislik", "site": "mm.mf", "ders_kodlari": ["MM"], "durum": "acik",
        "kaynaklar": [{"adres": f"https://content.duzce.edu.tr/file/{OLD}", "baslik": "Makine Mühendisliği - Final", "konu": "ders_sinav_programi"}]}}}
    (tmp_path / "bolum_kaynaklari.json").write_text(json.dumps(listing), encoding="utf-8")
    monkeypatch.setattr(degisim_bildir, "SOURCES_FILE", tmp_path / "bolum_kaynaklari.json")
    monkeypatch.setattr(degisim_bildir, "document_labels", lambda: LABELS)
    monkeypatch.setattr(degisim_bildir, "program_changes", lambda d, labels, _: program_changes(d, labels, TODAY))
    page = "".join(ROW.format(f"{n:08d}" + OLD[8:], f"Yönerge {n}", "") for n in range(12))

    class Session:
        def __init__(self):
            self.headers = {}

        def get(self, *_, **__):
            return SimpleNamespace(text=page, raise_for_status=lambda: None)

    monkeypatch.setattr(degisim_bildir, "UniversitySession", Session)

    def call(name, announcements, before=None):
        source = tmp_path / "duyurular.json"
        source.write_text(json.dumps(announcements), encoding="utf-8")
        folder, state = tmp_path / name, tmp_path / f"{name}.json"
        extra = ["--onceki", str(before)] if before else []
        assert degisim_bildir.main([str(source), str(state), "--cikti", str(folder), *extra]) == 0
        return folder, state

    return call


def test_degisiklik_sorulur_istek_birakilir_ve_ikinci_kez_sorulmaz(run):
    folder, state = run("ilk", data(item()))
    body = (folder / "konu.md").read_text(encoding="utf-8")
    assert "Makine Mühendisliği, final programı" in body and "28.12.2026" in body
    # Is akisi konuyu dalin adindan bulur; PR baglantisi ancak gelen dal denetlenince verilir.
    branch = (folder / "dal.txt").read_text(encoding="utf-8").replace("veri-istek/", "veri/")
    assert f"`{branch}`" in body and "compare/" not in body
    assert (folder / "baslik.txt").read_text(encoding="utf-8").startswith("1 değişiklik")
    request, listing = (json.loads((folder / "istek/data" / n).read_text(encoding="utf-8")) for n in ("veri_istegi.json", "bolum_kaynaklari.json"))
    assert read_request(request, listing) == [MM]  # bekcinin kendi denetiminden gecer
    assert listing["bolumler"][MM]["kaynaklar"][0]["adres"].endswith(NEW)
    assert len(json.loads(state.read_text(encoding="utf-8"))["mevzuat"]) == 12

    again, _ = run("ikinci", data(item()), before=state)
    assert not again.exists()


def test_istekte_yalniz_yeni_dosyanin_satiri_degisir(run):
    """Ilk istek butun listeyi yeniden bicimlendirmisti: 1700 satir fark, listeye dokunan her PR ile cakisma."""
    source = degisim_bildir.SOURCES_FILE
    compact = json.dumps(json.loads(source.read_text(encoding="utf-8")), ensure_ascii=False).replace('"kaynaklar": [', '"kaynaklar": [\n  ')
    source.write_text(compact + "\n", encoding="utf-8")
    folder, _ = run("satir", data(item()))
    assert (folder / "istek/data/bolum_kaynaklari.json").read_text(encoding="utf-8") == source.read_text(encoding="utf-8").replace(OLD, NEW)


@pytest.mark.parametrize("read, asked", [
    ("2026-12-31 17:36:38", False),  # degisiklik 17.31'de goruldu, dosya sonra okundu
    ("2026-12-31 11:51:15", True),  # dosya gorulmeden once okunmus: ici degismis olabilir
])
def test_yenileme_gorulduktan_sonra_okunan_dosya_sorulmaz(run, tmp_path, monkeypatch, read, asked):
    records = tmp_path / "knowledge_base.json"
    records.write_text(json.dumps([{"url": f"https://content.duzce.edu.tr/file/{OLD}", "cekim_tarihi": read}]), encoding="utf-8")
    monkeypatch.setattr(degisim_bildir, "RECORDS_FILE", records)
    folder, _ = run("alinmis", data({**item(files=[OLD], updated="2026-12-31"), "son_degisme": "2026-12-31T14:31:21+00:00"}))
    assert folder.exists() == asked


def test_hangi_dosya_oldugu_belirsizse_istek_birakilmaz(run):
    folder, _ = run("belirsiz", data(item(files=[NEW, OTHER])))
    assert not (folder / "istek").exists() and not (folder / "dal.txt").exists()
    assert "elle bakmak gerek" in (folder / "konu.md").read_text(encoding="utf-8")


# --- bot ---

def test_bot_eski_tabloyu_uyariyla_verir(no_models):
    bot = RAGChatbot().new_session(MM)
    chunk = next(c for c in bot.chunks if c.get("etiket") and "Final Sınav Programı" in c["etiket"].title and "content.duzce" in c["source_url"])
    search = AnnouncementSearch(SimpleNamespace(data=data(item())), today=lambda: TODAY)
    search.update()
    (marked,) = search.mark_replaced([chunk])
    assert "28.12.2026" in marked["uyari"] and marked["content"] == chunk["content"] and "uyari" not in chunk
    assert "yeniden yayımladı" in RAGChatbot._format_evidence_text(bot, [marked])

    same = AnnouncementSearch(SimpleNamespace(data=data(item(files=[chunk["source_url"].rsplit("/", 1)[1]]))), today=lambda: TODAY)
    same.update()
    assert same.mark_replaced([chunk]) == [chunk]


@pytest.mark.parametrize("unit, name, question, page_first", [
    # Tablosu veride olan bolum: tablo basta, uyarisiyla
    ("endustri_muhendisligi", "Endüstri Mühendisliği", "Finaller ne zaman başlıyor?", False),
    # Tablosu veride olmayan bolum: programin sayfasi (ya da bu sabahki duyurusu) basta kalir
    ("elektrik_elektronik_muhendisligi", "Elektrik-Elektronik Mühendisliği", "Devre Teorisi finali ne zaman?", True),
])
def test_one_alinan_program_ve_uyari_birlikte_calisir(no_models, monkeypatch, tmp_path, unit, name, question, page_first):
    if page_first:
        monkeypatch.setattr("core.chatbot.CHUNKS_FILE", str(write_chunks_without(EEM_TABLE, tmp_path / "chunks.json")))
    bot = RAGChatbot().new_session(unit)
    first = bot.hybrid_search(question, k=20)[0]
    assert first["etiket"].topic == "ders_sinav_programi" and first["etiket"].units == frozenset({unit})
    news = {"siteler": [{"site": "x.mf.duzce.edu.tr", "ad": name, "bolumler": [unit], "duyurular": [
        dict(item(), adres=first["source_url"] if page_first else "https://x.mf.duzce.edu.tr/duyuru/11a3/x")]}]}
    bot.announcement_search = AnnouncementSearch(SimpleNamespace(data=news), today=lambda: TODAY)
    bot.announcement_search.update()
    results = bot.hybrid_search(question, k=20)
    assert document_key(results[0]["source_url"]) == document_key(first["source_url"])
    assert any("duyuru" in result for result in results)
    assert ("uyari" in results[0]) is not page_first
