"""Bolum kalibi: secilmis kaynak listesi (data/bolum_kaynaklari.json), onu ceken pipeline/bolum_cek.py ve
yeni bolumun aramaya etkisi. Ag ve model yok."""

import json
from pathlib import Path

import pytest

from core.etiketler import document_key, label_errors, load_labels, read_labels_file
from core.intents import PROGRAM_SCOPE_HINTS, PROGRAM_SCOPE_LABELS, SCOPE_FACULTIES, infer_query_scope
from pipeline import bolum_cek
from pipeline.veri_guvenlik import check_departments

ROOT = Path(__file__).resolve().parents[1]
MAKINE, BM = "makine_muhendisligi", "bilgisayar_muhendisligi"
DEPARTMENTS = bolum_cek.load_departments()
FACULTIES = {unit: info for unit, info in bolum_cek.load_general().items() if unit != "universite"}
SITE = "https://mm.mf.duzce.edu.tr"


@pytest.mark.parametrize("unit", sorted(DEPARTMENTS))
def test_listedeki_bolumu_kod_taniyor(unit):
    """Kalip kopyalanirken unutulan adim burada gorunur: bolum her yerde tanimli olmali."""
    data = read_labels_file()
    name = data["birimler"][unit]["ad"]
    assert PROGRAM_SCOPE_LABELS[unit] == name
    assert DEPARTMENTS[unit]["site"] in PROGRAM_SCOPE_HINTS[unit]
    assert infer_query_scope(f"{name} bölümünde staj kaç gün?") == unit
    assert unit in SCOPE_FACULTIES


@pytest.mark.parametrize("unit", sorted({**DEPARTMENTS, **FACULTIES}))
def test_kaynak_listesi_duzgun(unit):
    data = read_labels_file()
    sources = {**DEPARTMENTS, **FACULTIES}[unit]["kaynaklar"]
    keys = [document_key(source["adres"]) for source in sources]
    assert len(keys) == len(set(keys))
    for source in sources:
        assert source["konu"] in data["konular"], source
        assert source["baslik"].startswith(data["birimler"][unit]["ad"] + " - "), source
        # Parcalayici ancak bu sinirlardaki basligi oldugu gibi kullanir (smart_chunker.process_entry).
        assert 3 <= len(source["baslik"].split()) and len(source["baslik"]) <= 140, source


def test_fakulte_belgesi_bolum_listesinde_tekrarlanmaz():
    """Ortak kural bir kez alinir: ayni belge hem fakultede hem bolumunde durursa iki kez cekilir."""
    owner = {}
    for unit, info in {**DEPARTMENTS, **bolum_cek.load_general()}.items():
        for source in info["kaynaklar"]:
            assert owner.setdefault(document_key(source["adres"]), unit) == unit, source


class FakeCrawler:
    """Agsiz tarayici: adresi "yok" ile bitenler alinamaz, "kisa" ile bitenler az metin verir."""

    full_tables = False

    def __init__(self):
        self.fetch_errors = {}

    def process_url(self, url, category):
        if url.endswith("yok"):
            self.fetch_errors[url] = "okunamayan_dosya: eski Office bicimi (.doc/.xls)"
            return None
        text = "Kısa bir metin parçası." if url.endswith("kisa") else "Öğrenciler staj defterini bölüme teslim eder. " * 12
        return {"url": url, "kategori": category, "icerik": text, "baslik": "STAJ", "icerik_tipi": "html"}


def _source(path, title="Makine Mühendisliği - Staj", topic="staj"):
    return {"adres": f"{SITE}/{path}", "baslik": title, "konu": topic}


def test_cekilen_kayit_listedeki_basligi_alir_ve_okunamayan_adiyla_yazilir():
    crawler = FakeCrawler()
    sources = [_source("sayfa/1a/staj"), _source("sayfa/2b/kisa", "Makine Mühendisliği - Form"),
               _source("sayfa/3c/yok", "Makine Mühendisliği - Ders Planı")]
    records, problems = bolum_cek.fetch(sources, crawler)
    assert crawler.full_tables is True  # Word tablolari yalniz bu yolda okunur
    assert [record["baslik"] for record in records] == ["Makine Mühendisliği - Staj", "Makine Mühendisliği - Form"]
    assert [(source["baslik"], reason.split(":")[0]) for source, reason in problems] == [
        ("Makine Mühendisliği - Form", "az metin"), ("Makine Mühendisliği - Ders Planı", "okunamayan_dosya")]
    report = bolum_cek.report_markdown(MAKINE, sources, records, problems)
    assert f"{SITE}/sayfa/3c/yok" in report and "Makine Mühendisliği - Ders Planı" in report


def test_ayni_belge_ikinci_kez_cekilince_kopya_olusmaz():
    old = [{"url": "https://bm.mf.duzce.edu.tr/sayfa/4a82/staj", "icerik": "bm"},
           {"url": f"{SITE}/sayfa/559B/eski-ad", "icerik": "eski"}]
    new = [{"url": f"{SITE}/sayfa/559b/staj", "icerik": "yeni"}]
    merged = bolum_cek.merge_records(old, new)
    assert [record["icerik"] for record in merged] == ["bm", "yeni"]


def test_etiketler_veriyle_birlikte_eklenir_ve_dosya_bicimi_korunur(tmp_path):
    path = tmp_path / "etiketler.json"
    original = (ROOT / "data" / "belge_etiketleri.json").read_text(encoding="utf-8")
    path.write_text(original, encoding="utf-8")
    sources = [_source("sayfa/fff1/staj"), _source("duyuru/fff2/x", "Makine Mühendisliği - Yaz Okulu", "yaz_okulu")]
    assert bolum_cek.add_labels(sources, MAKINE, path) == 2
    assert bolum_cek.add_labels(sources, MAKINE, path) == 0  # ikinci kosuda yeniden eklenmez
    data = read_labels_file(str(path))
    assert label_errors(data) == []
    label = load_labels(str(path)).label_for(f"{SITE}/sayfa/fff1/staj")
    assert label.units == {MAKINE} and label.levels == {"lisans"} and label.topic == "staj"
    # Yalniz satir eklendi: eski satirlarin hepsi yerinde, PR farki okunur kalir.
    assert set(original.splitlines()) - set(path.read_text(encoding="utf-8").splitlines()) <= {original.splitlines()[-3]}


def test_universite_geneli_sayfa_butun_ogrencilere_gorunur(tmp_path):
    path = tmp_path / "etiketler.json"
    path.write_text((ROOT / "data" / "belge_etiketleri.json").read_text(encoding="utf-8"), encoding="utf-8")
    source = {"adres": "https://duzce.edu.tr/sayfa/fff3/yurt", "baslik": "Düzce Üniversitesi - Yurt", "konu": "ogrenci_yasami"}
    assert bolum_cek.add_labels([source], "universite", path, general=True) == 1
    assert label_errors(read_labels_file(str(path))) == []
    label = load_labels(str(path)).label_for(source["adres"])
    assert label.units == {"universite"} and label.levels == {"on_lisans", "lisans", "lisansustu"}


@pytest.mark.parametrize("faculty", sorted(FACULTIES))
def test_fakulte_belgesi_yalniz_kendi_bolumlerine_gorunur(tmp_path, faculty):
    """"genel" altindaki fakulte girisi: kural bolumlere kopyalanmadan birim agaciyla hepsine gider."""
    from core.intents import belongs_to_other_faculty

    path = tmp_path / "etiketler.json"
    path.write_text((ROOT / "data" / "belge_etiketleri.json").read_text(encoding="utf-8"), encoding="utf-8")
    source = {"adres": "https://duzce.edu.tr/sayfa/fff4/sinav", "konu": "sinavlar",
              "baslik": f"{load_labels().units[faculty]['ad']} - Sınav Kuralları"}
    assert bolum_cek.add_labels([source], faculty, path, general=True) == 1
    assert label_errors(read_labels_file(str(path))) == []
    labels = load_labels(str(path))
    label = labels.label_for(source["adres"])
    assert label.units == {faculty} and label.levels == {"lisans"} and label.reason.startswith("fakültenin")
    own = {unit for unit, info in DEPARTMENTS.items() if f"{info['fakulte']}_fakultesi" == faculty}
    assert len(own) >= 4
    for unit in [*DEPARTMENTS, BM]:
        assert labels.applies_to_unit(label, unit) == (unit in own), unit
        assert belongs_to_other_faculty({"source_title": source["baslik"]}, unit) == (unit not in own), unit


def test_agacta_olmayan_birim_etiketlenmez(tmp_path):
    path = tmp_path / "etiketler.json"
    path.write_text((ROOT / "data" / "belge_etiketleri.json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="uydurma_fakultesi"):
        bolum_cek.add_labels([_source("sayfa/fff5/x")], "uydurma_fakultesi", path, general=True)


def test_tek_bozuk_dosya_bolumu_dusurmez():
    class Broken(FakeCrawler):
        def process_url(self, url, category):
            if "bozuk" in url:
                raise ValueError("okunamadi")
            return super().process_url(url, category)

    records, problems = bolum_cek.fetch([_source("sayfa/1/bozuk"), _source("sayfa/3/staj")], Broken())
    assert len(records) == 1 and "okunurken hata: ValueError" in problems[0][1]


def test_cogu_alinamazsa_veri_degismez(tmp_path, monkeypatch, capsys):
    kb = tmp_path / "kb.json"
    kb.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(bolum_cek, "KB", kb)
    monkeypatch.setattr(bolum_cek, "load_departments", lambda: {MAKINE: {"site": "x", "kaynaklar": [
        _source("sayfa/1/yok"), _source("sayfa/2/yok"), _source("sayfa/3/staj")]}})
    monkeypatch.setattr(bolum_cek, "make_crawler", FakeCrawler)
    assert bolum_cek.main([MAKINE]) == 2
    assert kb.read_text(encoding="utf-8") == "[]"
    assert "DURDU" in capsys.readouterr().out


def test_ham_yalniz_belgelerin_aslini_kaydeder_veriye_dokunmaz(tmp_path):
    files = {"a1": b"%PDF-1.7 ...", "b2": b"PK\x03\x04...xl/workbook.xml", "c3": b"PK\x03\x04...word/document.xml",
             "d4": b"\xff\xd8\xff\xe0"}

    class Response:
        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            if not self.content:
                raise ValueError("404")

    class RawCrawler:
        is_document_url = staticmethod(lambda url: "/file/" in url)

        def _get(self, url, timeout):
            return Response(files.get(url.rsplit("/", 1)[-1], b""))

    host = "https://content.duzce.edu.tr/file"
    sources = [{"adres": f"{host}/{key}", "baslik": f"Makine Mühendisliği - {key}"} for key in [*files, "yok"]]
    sources.append(_source("sayfa/1a/staj"))  # sayfa: metni zaten eksiksiz okunuyor
    saved, problems = bolum_cek.save_raw(sources, RawCrawler(), tmp_path)
    assert [item["dosya"] for item in saved] == ["a1.pdf", "b2.xlsx", "c3.docx", "d4.jpg"]
    assert (tmp_path / "a1.pdf").read_bytes() == files["a1"]
    assert [source["baslik"] for source, _ in problems] == ["Makine Mühendisliği - yok"]


def test_bekleyen_belge_veriye_girmez_asli_once_o_indirilir(tmp_path):
    """Metni guvenle okunamayan belge (gun-saat izgarasi, taranmis resim) listede "bekliyor" diye durur."""
    host = "https://content.duzce.edu.tr/file"
    read = {"adres": f"{host}/a1", "baslik": "Mimarlık - Staj Yönergesi", "konu": "staj"}
    waiting = {"adres": f"{host}/b2", "baslik": "Mimarlık - Final Programı", "konu": "ders_sinav_programi", "bekliyor": "gün ve saat ızgarası"}
    asked = []

    class Crawler:
        fetch_errors = {}
        is_document_url = staticmethod(lambda url: "/file/" in url)

        def process_url(self, url, category):
            asked.append(url)
            return {"url": url, "icerik": "Staj süresi. " * 50}

        def _get(self, url, timeout):
            asked.append(url)
            return type("Response", (), {"content": b"%PDF-1.7", "raise_for_status": lambda self: None})()

    records, problems = bolum_cek.fetch([read, waiting], Crawler())
    assert asked == [read["adres"]] and [r["url"] for r in records] == [read["adres"]]
    assert problems == [(waiting, "bekliyor: gün ve saat ızgarası")]
    asked.clear()
    bolum_cek.save_raw([read, waiting], Crawler(), tmp_path)
    assert asked == [waiting["adres"]]
    assert not check_departments({"mimarlik": {"kaynaklar": [read, waiting]}})


def test_bekleyen_belge_parcalarda_yok():
    listing = json.loads((ROOT / "data" / "bolum_kaynaklari.json").read_text(encoding="utf-8"))
    waiting = {document_key(source["adres"]) for part in ("bolumler", "genel") for info in listing[part].values()
               for source in info["kaynaklar"] if source.get("bekliyor")}
    chunks = json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))
    assert waiting and not waiting & {document_key(chunk["source_url"]) for chunk in chunks}


def test_elle_okunan_belge_yeniden_cekilmez():
    """Izgara tabloyu ve taranmis resmi okuyucu yanlis okur: gozle okunup veriye konan metnin ustune yazmamali."""
    source = {"adres": "https://content.duzce.edu.tr/file/c3", "baslik": "Mimarlık - Final Programı", "konu": "ders_sinav_programi", "elle": "gün ve saat ızgarası, 30 Aralık 2026"}
    records, problems = bolum_cek.fetch([source], crawler=type("Crawler", (), {"fetch_errors": {}})())
    assert records == [] and problems == [(source, "yeniden çekilmedi, elle okundu: gün ve saat ızgarası, 30 Aralık 2026")]
    assert not check_departments({"mimarlik": {"kaynaklar": [source]}})


def test_elle_okunan_belgeler_veride():
    listing = json.loads((ROOT / "data" / "bolum_kaynaklari.json").read_text(encoding="utf-8"))
    by_hand = {document_key(source["adres"]) for part in ("bolumler", "genel") for info in listing[part].values()
               for source in info["kaynaklar"] if source.get("elle")}
    chunks = json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))
    assert by_hand and by_hand <= {document_key(chunk["source_url"]) for chunk in chunks}


@pytest.mark.parametrize("name, rows, line", [
    ("Mimarlık", 54, "Tarih: 07.01.2027 Perşembe | Saat: 13.00-16.40 | Sınıf: 4. sınıf | Ders Kodu: MMR 401 | Ders Adı: Mimari Tasarım-5 (B Grubu)"),
    # Hucrede yazan saat, satirin saatinden once gelir.
    ("Ağaç İşleri Endüstri Mühendisliği", 33, "Tarih: 07.01.2027 Perşembe | Saat: 14.15-16.50 | Sınıf: 3. sınıf | Ders Kodu: AEM331"),
])
def test_izgara_final_programi_satir_satir_veride(name, rows, line):
    chunks = json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))
    text = "\n".join(c["content"] for c in chunks if (c.get("source_title") or "") == f"{name} - 2026-2027 Güz Final Sınav Programı")
    assert text.count("| Ders Adı: ") == rows and line in text


def test_word_tablosu_satir_satir_okunur():
    docx = pytest.importorskip("docx")
    from pipeline.crawler import docx_text

    document = docx.Document()
    document.add_paragraph("Ders planı")
    table = document.add_table(rows=2, cols=2)
    for row, values in zip(table.rows, (("Kod", "Ders"), ("MM101", "Statik"))):
        for cell, value in zip(row.cells, values):
            cell.text = value
    document.add_paragraph("Son satır")
    assert docx_text(document, tables=True).split("\n") == ["Ders planı", "Kod | Ders", "MM101 | Statik", "Son satır"]
    assert docx_text(document).split("\n") == ["Ders planı", "Son satır"]  # butun site taramasi eskisi gibi


# --- Aramaya etkisi: gercek veriye uc ornek Makine belgesi eklenir (yalniz BM25). ---

@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    import core.chatbot as chatbot
    import core.etiketler as etiketler
    import core.sources as sources

    path = tmp_path_factory.mktemp("etiket") / "etiketler.json"
    path.write_text((ROOT / "data" / "belge_etiketleri.json").read_text(encoding="utf-8"), encoding="utf-8")
    examples = [
        (_source("sayfa/fff1/staj", "Makine Mühendisliği - Staj Örneği"),
         "Staj başvurusunun bütün işlemleri staj başlangıcından 25 iş günü öncesine kadar tamamlanır. Staj defteri bölüm sekreterliğine teslim edilir."),
        (_source("sayfa/fff2/yaz", "Makine Mühendisliği - Yaz Okulu Örneği", "yaz_okulu"),
         "Yaz okulunda başka üniversiteden ders almak isteyen öğrenci Form 7 doldurur."),
        (_source("sayfa/fff3/cap", "Makine Mühendisliği - Çift Anadal Örneği", "cap_yandal"),
         "Makine Mühendisliği çift anadal programına Endüstri, Biyomedikal ve Mekatronik öğrencileri başvurabilir."),
    ]
    bolum_cek.add_labels([source for source, _ in examples], MAKINE, path)
    labels = load_labels(str(path))
    patch = pytest.MonkeyPatch()
    patch.setattr(chatbot, "ENABLE_RERANKER", False)
    patch.setattr(chatbot.RAGChatbot, "_read_vector_store_count", lambda self: 0)
    for module in (sources, etiketler):
        patch.setattr(module, "document_labels", lambda: labels)
    import core.intents as intents

    patch.setattr(intents, "document_labels", lambda: labels)
    chunks = json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))
    chunks += [
        {"content": f"{source['baslik']} {text}", "source_url": source["adres"], "source_title": source["baslik"],
         "kategori": source["konu"], "chunk_id": f"ornek-{n}"}
        for n, (source, text) in enumerate(examples)
    ]
    data = tmp_path_factory.mktemp("veri") / "chunks.json"
    data.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    patch.setattr(chatbot, "CHUNKS_FILE", str(data))
    yield chatbot.RAGChatbot()
    patch.undo()


def _search(engine, scope, question, k=20):
    return engine.new_session(scope).hybrid_search(question, k=k)


@pytest.mark.parametrize("question", [
    "Staj başvurusunu ne zamana kadar tamamlamalıyım?",
    "Yaz okulunda başka üniversiteden ders almak için hangi form gerekiyor?",
    "Çift anadal programına kimler başvurabilir?",
])
def test_her_bolum_kendi_belgesini_gorur_obur_bolumunkini_gormez(engine, question):
    makine = [chunk["source_url"] for chunk in _search(engine, MAKINE, question)]
    bilgisayar = [chunk["source_url"] for chunk in _search(engine, BM, question)]
    assert any("mm.mf." in url for url in makine) and not any("//bm.mf." in url for url in makine)
    assert not any("mm.mf." in url for url in bilgisayar)


def test_makine_secilince_muafiyet_esaslari_ve_formu_gelir(engine):
    """Bolumun kendi muafiyet belgesi zayif; universitenin esaslari ile fakultenin FR06 formu onu tamamlar."""
    keys = {document_key(chunk["source_url"]) for chunk in _search(engine, MAKINE, "Ders muafiyeti için nasıl başvururum, hangi form gerekli?")}
    assert keys & {"belge:269c7e6f-f93c-46f3-a28e-1ed323a721d1", "belge:b67441bf-8724-4f5a-b340-a963f8354d6a"}
    assert "belge:40716b35-26c7-4c56-9913-2d64d0a70c63" in keys


def test_belgeler_celisirse_bolumunku_yazilir_oteki_belirtilir(engine, fake_llm):
    engine.new_session(MAKINE).chat("Staj başvurusunu ne zamana kadar tamamlamalıyım?")
    prompt = fake_llm[-1]["prompt"]
    assert "Öğrencinin bölümü: Makine Mühendisliği" in prompt
    assert "farklı süre, tarih ya da sayı veriyorsa Makine Mühendisliği belgesindekini kural olarak yaz" in prompt


# --- Pilot testi ve toplu olcum ---

def test_pilot_sorulari_ayri_ve_kaynaklari_tanimli():
    pilot = json.loads((ROOT / "data" / "pilot_makine_questions.json").read_text(encoding="utf-8"))
    questions = [case["turns"][-1] for case in pilot["cases"]]
    golden = json.loads((ROOT / "data" / "golden_questions.json").read_text(encoding="utf-8"))
    heldout = json.loads((ROOT / "data" / "heldout_questions.json").read_text(encoding="utf-8"))["cases"]
    others = {q for case in golden for q in [case["query"], *case.get("query_variants", [])]}
    others |= {turn for case in heldout for turn in case["turns"]}
    assert not others & set(questions) and len(set(questions)) == len(questions)
    assert pilot["program"] == MAKINE and all(case["beklenen"] for case in pilot["cases"])
    assert {case["behavior"] for case in pilot["cases"]} <= set(pilot["behaviors"])
    listed = {document_key(source["adres"]) for source in DEPARTMENTS[MAKINE]["kaynaklar"]}
    labels = load_labels()
    for case in pilot["cases"]:
        if "source_url" in case:
            assert document_key(case["source_url"]) in listed or labels.label_for(case["source_url"]), case["id"]


def test_toplu_kosu_uc_seti_dogru_bolumle_sorar():
    workflow = (ROOT / ".github" / "workflows" / "k2-answers.yml").read_text(encoding="utf-8")
    assert "options: [golden, heldout, english, pilot_makine, toplu]" in workflow
    assert 'SETS="golden heldout pilot_makine"' in workflow
    assert 'if [ "$SET" = "pilot_makine" ]; then PROGRAM="makine_muhendisligi"; fi' in workflow


@pytest.mark.parametrize("unit", sorted(DEPARTMENTS))
def test_arayuz_secenegi_bolumun_durumuyla_ayni(unit):
    """Testi gecmemis bolum arayuzde kapali durur ya da hic yazmaz ve belgeleri baska soruya gelmez."""
    site = (ROOT / "web" / "src" / "config" / "site.ts").read_text(encoding="utf-8")
    lines = [line for line in site.splitlines() if f'value: "{unit}"' in line]
    waiting = DEPARTMENTS[unit]["durum"] == "hazirlik"
    assert len(lines) == 1 or (waiting and not lines)
    assert all(("closed: true" in line) == waiting for line in lines)
    assert bool(load_labels().units[unit].get("hazirlik")) == waiting


def test_yeni_bolum_yalniz_listeden_taninir(monkeypatch):
    """Koda ve etiket dosyasina satir eklemeden: ad, site, fakulte, ders kodu ve hazirlik isareti listeden gelir."""
    import importlib

    from core import bolumler, etiketler, intents

    new = {"ad": "Deneme Mühendisliği", "fakulte": "muhendislik", "site": "deneme.mf.duzce.edu.tr", "ders_kodlari": ["DNM"],
           "durum": "hazirlik", "kaynaklar": []}
    listed = {**bolumler.departments(), "deneme_muhendisligi": new}
    try:
        monkeypatch.setattr(bolumler, "departments", lambda: listed)
        fresh = importlib.reload(intents)
        assert fresh.infer_query_scope("Deneme Mühendisliği bölümünde staj kaç gün?") == "deneme_muhendisligi"
        assert fresh.infer_course_code_scope("DNM 101 kaç AKTS?") == "deneme_muhendisligi"
        assert fresh.PROGRAM_SCOPE_LABELS["deneme_muhendisligi"] == new["ad"]
        assert fresh.SCOPE_FACULTIES["deneme_muhendisligi"] == "muhendislik"
        labels = etiketler.load_labels()
        assert labels.unit_chain("deneme_muhendisligi") == ["deneme_muhendisligi", "muhendislik_fakultesi", "universite"]
        assert labels.units["deneme_muhendisligi"]["hazirlik"] is True
        assert labels.units["deneme_muhendisligi"]["soruda"] == ["deneme muhendis"]
    finally:
        monkeypatch.undo()
        importlib.reload(intents)


@pytest.mark.parametrize("question,scope", [
    ("Orman Endüstri Mühendisliği stajı kaç gün?", "orman_endustri_muhendisligi"),
    ("Ağaç İşleri Endüstri Mühendisliği stajı", "agac_isleri_endustri_muhendisligi"),
    ("İşletmede Mesleki Eğitim dersi ne zaman seçilir?", ""),
    ("İşletme bölümünde İşletmede Mesleki Eğitim var mı?", "isletme"),
    ("Makine Mühendisliğinde işletmede mesleki eğitim var mı?", MAKINE),
    ("Resim bölümünde final programı nerede?", "resim"),
    ("Müzik öğrencisiyim, formasyon alabilir miyim?", "muzik"),
    ("Heykel okuyorum, staj var mı?", "heykel"),
    ("Başvuruda resim yükleyemiyorum, ne yapmalıyım?", ""),  # tek kelimelik ad gunluk kelimedir
    ("Müzik kulübüne nasıl üye olurum?", ""),
    ("Peyzaj Mimarlığı stajı kaç gün?", "peyzaj_mimarligi"),
    ("YBS bölümünde çift anadal var mı?", "yonetim_bilisim_sistemleri"),
    ("Şantiye stajı kaç gün?", ""),  # Mimarlık'ta da zorunlu; yalniz Insaat sayilinca Mimarlik ogrencisinin secimi dusuyordu
])
def test_bir_bolumun_adi_baskasininkine_karismaz(question, scope):
    assert infer_query_scope(question) == scope
