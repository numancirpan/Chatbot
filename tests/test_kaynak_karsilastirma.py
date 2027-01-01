"""Eldeki veriyle bugunku kaynak karsilastirmasi: gercek fark bulunur, menu ve yer degisikligi fark sayilmaz,
acilamayan kaynak "ayni" sayilmaz, bir fark bir kez sorulur."""
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
import requests

from pipeline import dosya_karsilastir, google_tablo, kaynak_bildir, kaynak_karsilastir
from pipeline.kaynak_karsilastir import CHANGED, FORMAT, MISSING, SAME, UNREAD, Source, judge, load_sources, sources_in_use

NOW = datetime(2027, 1, 4, 8, 17, tzinfo=kaynak_bildir.ISTANBUL)
SHEET_URL = "https://docs.google.com/spreadsheets/d/1oiPS4DQhZK3_b0IFFvKhqp9AIksoXYSr/edit?gid=1759041319"
ESKI = "Bitirme Projesi teslimi\n\n04.01.2027 Pazar günü saat 16:00'a kadar raporun ciltli hali bölüm sekreterliğine teslim edilir."
YENI = ESKI.replace("Pazar günü", "Pazartesi günü")


def _record(url, text, **extra):
    return {"url": url, "icerik": text, "icerik_tipi": "html", "baslik": "Bitirme Projesi", "kategori": "duyuru",
            "icerik_hash": "eski", "cekim_tarihi": "2026-12-20 10:00:00", **extra}


def _source(text=ESKI, url="https://endustri.mf.duzce.edu.tr/duyuru/b8e5/bitirme", kind="sayfa", summary=False):
    return Source(url, "Bitirme Projesi", kind, _record(url, text), summary)


# --- karsilastirma ---

def test_bilinen_fark_bulunur_ve_yan_yana_yazilir():
    """30 Aralik'ta gercekten degisen sayfa: Endustri, bitirme projesi teslim gunu."""
    state, changes = judge(ESKI, YENI)
    assert state == CHANGED and len(changes) == 1
    before, after = kaynak_bildir.side_by_side(*changes[0])
    assert "04.01.2027 **Pazar** günü" in before and "04.01.2027 **Pazartesi** günü" in after


@pytest.mark.parametrize("yeni", [ESKI.replace("\n\n", "\n"), ESKI.replace("teslimi", "teslimi  "), "\n\n".join(reversed(ESKI.split("\n\n")))])
def test_yalniz_bicim_farki_sorulmaz(yeni):
    assert judge(ESKI, yeni) == (FORMAT, [])


def test_tek_rakam_degisse_de_gorulur():
    assert judge(ESKI, ESKI.replace("16:00", "17:00"))[0] == CHANGED


def test_eklenen_ve_kalkan_blok_ayri_yazilir():
    assert judge(ESKI, ESKI + "\n\nSunumlar çevrim içi yapılacaktır.")[1] == [("", "Sunumlar çevrim içi yapılacaktır.")]
    assert judge(ESKI + "\n\nSunumlar çevrim içi yapılacaktır.", ESKI)[1] == [("Sunumlar çevrim içi yapılacaktır.", "")]


def test_blogun_ucuna_eklenen_ya_da_silinen_yazi_eskisiyle_yan_yana_gelir():
    short = "Raporun ciltli hali bölüm sekreterliğine teslim edilir."
    longer = short + " Geç gelen rapor alınmaz."
    assert judge(short, longer)[1] == [(short, longer)] and judge(longer, short)[1] == [(longer, short)]
    assert "**Geç gelen rapor alınmaz.**" in kaynak_bildir.side_by_side(short, longer)[1]


def test_okuyucunun_tekrari_fark_sayilmaz():
    """Tablo satiri ve icindeki paragraflar iki kez okunabilir; kayitta hangisi varsa o kalir."""
    row = "Akademik başarı düzeyi %50 (toplam 100 puan üzerinden)"
    parts = "Akademik başarı düzeyi\n\n%50 (toplam 100 puan üzerinden)"
    clean = kaynak_karsilastir.without_repeats
    assert clean(row, f"{row}\n\n{parts}") == row and clean(parts, f"{row}\n\n{parts}") == parts
    changed = clean(parts, f"{row}\n\n{parts}".replace("%50", "%60"))
    assert changed == parts.replace("%50", "%60") and judge(parts, changed)[0] == CHANGED
    assert clean(ESKI, ESKI + "\n\nSunumlar çevrim içi.") == ESKI + "\n\nSunumlar çevrim içi."


class _Response:
    is_redirect = False

    def __init__(self, url, text="", status=200, location=""):
        self.url, self.text, self.status_code, self.encoding = url, text, status, ""
        self.headers = {"Location": location}
        self.is_redirect = bool(location)


class _Session:
    pages = {}
    asked = []

    def __init__(self):
        self.headers = {}

    def get(self, url, **_):
        self.asked.append(url)
        found = self.pages.get(url)
        if found is None:
            raise requests.ConnectionError("baglanti yok")
        return found


@pytest.fixture
def site(monkeypatch):
    monkeypatch.setattr(_Session, "pages", {})
    monkeypatch.setattr(_Session, "asked", [])
    monkeypatch.setattr(kaynak_karsilastir, "UniversitySession", _Session)
    return _Session


def _html(text, extra=""):
    return "<html><body><main>" + "".join(f"<p>{block}</p>" for block in text.split("\n\n")) + extra + "</main></body></html>"


def test_sayfalarin_sonuclari(site):
    base = "https://endustri.mf.duzce.edu.tr/duyuru/"
    sources = [_source(url=base + name) for name in ("ayni", "degisen", "yok", "bozuk", "kapali")]
    guid = "0cbab535-65f1-4dcb-8f93-84e9d7e57634"
    site.pages = {
        base + "ayni": _Response(base + "ayni", _html(ESKI, f'<a href="https://content.duzce.edu.tr/file/{guid}">Form 1</a>')),
        base + "degisen": _Response(base + "degisen", _html(YENI)),
        base + "yok": _Response(base + "yok", status=404),
        base + "bozuk": _Response(base + "bozuk", status=500),
    }
    results = kaynak_karsilastir.compare_pages(sources, [source.record for source in sources])
    assert [results[source.url]["durum"] for source in sources] == [SAME, CHANGED, MISSING, UNREAD, UNREAD]
    assert results[base + "ayni"]["baglantilar"] == {guid: "Form 1"}
    assert "Pazartesi" in results[base + "degisen"]["metin"]


def test_http_yonlendirmesi_https_olarak_izlenir(site):
    old = "https://duzce.edu.tr/akademik-takvim"
    site.pages = {old: _Response(old, location="http://w3.api.duzce.edu.tr/akademik-takvim"),
                  "https://w3.api.duzce.edu.tr/akademik-takvim": _Response("https://w3.api.duzce.edu.tr/akademik-takvim", status=404)}
    assert kaynak_karsilastir.read_page(old, site()).status == MISSING
    assert all(url.startswith("https://") for url in site.asked)


def test_ana_sayfaya_yonlenen_adres_kalkmis_sayilir(site):
    old = "https://sks.duzce.edu.tr/duyuru/1/x"
    site.pages = {old: _Response("https://sks.duzce.edu.tr/", _html(ESKI))}
    assert kaynak_karsilastir.read_page(old, site()).status == MISSING


def test_dosya_iki_okuma_bicimiyle_denenir():
    """Kayit tablosuz okunmus olabilir; okuyucunun farki dosyanin degistigi anlamina gelmez."""
    url = "https://content.duzce.edu.tr/file/0cbab535-65f1-4dcb-8f93-84e9d7e57634"

    class Crawler:
        full_tables, side_names, fetch_errors = False, (), {}
        downloads = 0

        def _get(self, address, timeout):
            self.downloads += 1
            response = _Response(address)
            response.content = b"%PDF"
            return response

        def _sniffed_document_text(self, address):
            self._get(address, 30)
            return (ESKI + "\n[TABLO]\n4 OCAK | 12:00\n[/TABLO]" if self.full_tables else ESKI), "pdf"

    crawler, download = Crawler(), Crawler._get
    result = kaynak_karsilastir.compare_files([_source(url=url, kind="dosya")], crawler)[url]
    assert result["durum"] == SAME and crawler.downloads == 1 and download is Crawler._get


def test_her_kaynak_bir_kez_ve_bir_sinifta():
    sources = load_sources()
    urls = [source.url for source in sources]
    assert len(urls) == len(set(urls)) > 400
    kinds = {source.url: source.kind for source in sources}
    assert kinds[SHEET_URL] == "tablo"
    assert all(kinds[url] == "elle" for url in urls if "ebs.duzce.edu.tr" in url)
    programs = [source for source in sources if source.kind == "dosya" and kaynak_karsilastir.is_program(source)]
    assert 5 <= len(programs) <= 60


def test_elle_yazilmis_ozet_metinle_karsilastirilmaz():
    url = "https://ef.duzce.edu.tr/duyuru/1/kayit"
    chunk = {"source_url": url, "source_title": "Kayıt"}
    (source,) = sources_in_use([_record(url, "özet")], [chunk], [_record(url, "özet")])
    assert source.summary and source.kind == "sayfa"


# --- Google tablosu ---

SHEET = """Bölüm,,,,,,
1. Sınıf,,,,,,
Ders Kodu,Ders Adı,Gün,Tarih,Başlangıç,Salon,Not
BM101,BM111 – Algoritmalar,Pazartesi,04.01.2027,12:00,"Z1, Z2",
TDB121,Türk Dili I,Salı,05.01.2027,10:00,Salonlar panoda duyurulacaktır.,Ortak Sınav
Proje Dersleri,,,,,,
Ders Kodu,Ders Adı,Durum
BM439,Bilgisayar Görmesi,Proje
"""
RECORD = """Program 30 Aralık 2026 tarihinde okunmuştur. Proje dersleri: BM439 Bilgisayar Görmesi.

[TABLO] Final programı, 1. sınıf
4 OCAK PAZARTESİ | 12:00 | 1.SINIF | BM101/BM111 Algoritmalar | Salon: Z1, Z2
5 OCAK SALI | 10:00 | 1.SINIF | TDB121 Türk Dili I | Salonlar panoda duyurulacaktır | Ortak Sınav
[/TABLO]"""


def test_tablo_satirlari_kayitla_ayni_bicimde():
    assert google_tablo.update_record(RECORD, SHEET) == RECORD


def test_tabloda_salon_degisince_yalniz_o_satir_degisir():
    state, changes = judge(RECORD, google_tablo.update_record(RECORD, SHEET.replace('"Z1, Z2"', '"Z5, Z6"')))
    assert state == CHANGED and len(changes) == 1 and changes[0][1].endswith("Salon: Z5, Z6")


@pytest.mark.parametrize("sheet", [
    SHEET.replace("Başlangıç", "Saat"), SHEET.replace("12:00", "öğlen"), "bos,,\n", SHEET.replace("04.01.2027,12:00", "04.01.2027,09:00"),
    SHEET.replace("BM439,", "BM440,"), SHEET.replace("1. Sınıf", "2. Sınıf"),
])
def test_anlasilmayan_tablo_tahmin_edilmez(sheet):
    with pytest.raises(ValueError):
        google_tablo.update_record(RECORD, sheet)


def test_eldeki_tablo_kaydi_test_dosyasindan_yeniden_kurulur():
    """Bugunku kayit ile tests/veri'deki tablo ayni satirlari tasir; bicimlendirici gercek veride denenmis olur."""
    sheet_id, path = next(iter(kaynak_bildir.SHEET_TESTS.items()))
    record = next(source.record for source in load_sources() if source.kind == "tablo" and sheet_id in source.url)["icerik"]
    rows = path.read_text(encoding="utf-8").splitlines()[1:]
    levels = {}
    for row in rows:
        levels.setdefault(row[0], []).append(row[2:])
    header = "Ders Kodu,Ders Adı,Gün,Tarih,Başlangıç,Salon,Not"
    sheet = "\n".join(line for level, lines in levels.items() for line in (f"{level}. Sınıf,,,,,,", header, *lines))
    assert google_tablo.update_record(record, sheet) == record
    assert google_tablo.plain_csv(sheet).splitlines()[1:] == rows


def test_okuma_tarihi_yenilenir():
    assert "18 Ağustos 2027 tarihinde okunmuştur" in google_tablo.with_read_date(RECORD, date(2027, 8, 18))


# --- soru ve durum ---

def _state(**changes):
    return {**kaynak_bildir.EMPTY_STATE, **changes}


def _result(old=ESKI, new=YENI):
    state, changes = judge(old, new)
    return {"durum": state, "metin": new, "fark": changes, "baglantilar": {}}


def test_fark_bir_kez_sorulur_kapatilan_yeniden_gelmez():
    source = _source()
    found = kaynak_bildir.find([source], {source.url: _result()}, _state())
    new, waiting, asked = kaynak_bildir.split_findings(found, {}, set())
    assert [finding.source for finding in new] == [source] and not waiting
    asked[source.url]["konu"] = 170
    new, waiting, kept = kaynak_bildir.split_findings(found, asked, {170})
    assert not new and waiting == found and kept == asked  # konu acik: bir sonraki dala yine girer
    new, waiting, _ = kaynak_bildir.split_findings(found, asked, set())
    assert not new and not waiting  # konuyu kapatti
    again = kaynak_bildir.find([source], {source.url: _result(new=YENI.replace("16:00", "12:00"))}, _state())
    assert kaynak_bildir.split_findings(again, asked, set())[0] == again  # yeni bir degisiklik yeniden sorulur


def test_acilamayan_ayni_sayilmaz_ucuncu_gun_sorulur():
    source = _source()
    results = {source.url: {"durum": UNREAD, "neden": "site 500 hatasi verdi"}}
    others = {f"https://x.duzce.edu.tr/{n}": {"durum": SAME} for n in range(5)}
    state = _state()
    for day in range(3):
        assert not kaynak_bildir.find([source], results, state)
        counts = kaynak_bildir.count([source], results, [])
        assert counts["acilamayan"] == 1 and counts["ayni"] == counts["karsilastirilan"] == 0
        state = kaynak_bildir.next_state(state, NOW + timedelta(days=day), [source], {**results, **others}, results, {})
    (finding,) = kaynak_bildir.find([source], results, state)
    assert "3 gündür açılamıyor" in finding.note and not finding.text


def test_bosalan_sayfa_icin_veri_hazirlanmaz():
    source = _source()
    (finding,) = kaynak_bildir.find([source], {source.url: _result(new="Sayfa hazırlanıyor.")}, _state())
    assert not finding.text and "çok kısa" in finding.note


def test_elle_duzenlenen_kaydin_kaynagi_onceki_okumasiyla_karsilastirilir():
    """Bizdeki metin sayfadan farklidir (dosya adlari eklenmis); fark ancak sayfa degisince sorulur, metin hazirlanmaz."""
    source = _source(text="Final programı. Sayfadaki dosyalar: İşletme.", summary=True)
    day1 = {source.url: {"durum": SAME, "iz": "Final programı\n\n28.12.2026 tarihinde güncellenmiştir."}}
    day2 = {source.url: {"durum": SAME, "iz": "Final programı\n\n02.01.2027 tarihinde güncellenmiştir."}}
    assert not kaynak_bildir.find([source], day1, _state())
    state = kaynak_bildir.next_state(_state(), NOW, [source], day1, day1, {})
    (finding,) = kaynak_bildir.find([source], day2, state)
    text = "\n".join(kaynak_bildir._finding_lines(finding))
    assert not finding.text and "elle bakmak gerek" in text and "kalkmış: 28.12.2026" in text and "eklenmiş: 02.01.2027" in text
    state = kaynak_bildir.next_state(state, NOW, [source], day2, day2, {})
    assert kaynak_bildir.find([source], day2, state) == [finding]  # kayit yenilenene kadar fark durur
    renewed = source._replace(record={**source.record, "icerik": "Final programı, 2 Ocak hali."})
    assert not kaynak_bildir.find([renewed], day2, state)


def test_elle_isaretli_kaynaklar_okuyucunun_metniyle_yarismaz():
    """Uc fakultenin sayfalarina elle eklenen yazilar "degisti" sanilip silinmesin."""
    marked = {source["adres"] for source in kaynak_karsilastir._listed() if source.get("elle")}
    summaries = {source.record["url"] for source in load_sources() if source.summary}
    assert "https://if.duzce.edu.tr/sayfa/1a2e/sinav-programlari" in marked
    in_data = {source.record["url"] for source in load_sources()}
    assert marked & in_data <= summaries


def test_eski_dosya_sonucu_yenilenen_veriyi_yeniden_sormaz():
    old = _result()
    source = _source(text=YENI, url="https://content.duzce.edu.tr/file/x", kind="dosya")
    assert kaynak_bildir.resolve(source, old, {})["durum"] == SAME


def test_elle_bakilmis_dosya_degismedikce_sorulmaz():
    source = _source(url="https://content.duzce.edu.tr/file/x", kind="dosya")
    read, reviewed = {**_result(), "iz": "a1"}, {source.url: "a1"}
    assert kaynak_bildir.resolve(source, read, reviewed) == {"durum": SAME, "iz": "a1"}
    assert kaynak_bildir.resolve(source, {**read, "iz": "b2"}, reviewed)["durum"] == CHANGED


def test_incelenen_dosyalar_bizim_kaynaklarimiz():
    files = {source.url for source in load_sources() if source.kind == "dosya"}
    reviewed = kaynak_bildir.reviewed_files()
    assert reviewed and reviewed.keys() <= files and all(len(trace) == 64 for trace in reviewed.values())


def test_konu_metni_onay_yolunu_ve_iki_hali_yazar():
    source = _source()
    found = kaynak_bildir.find([source], {source.url: _result()}, _state())
    text = kaynak_bildir.issue_body(found, [], 0, "veri/kaynak-20270104-0817", "numancirpan/Chatbot")
    assert "Bizde: 04.01.2027 **Pazar**" in text and "Şimdi: 04.01.2027 **Pazartesi**" in text
    assert "compare/main...veri/kaynak-20270104-0817?expand=1" in text and "bu konuyu kapat" in text


def test_siteden_gelen_metin_konuda_baglanti_ya_da_etiket_olmaz():
    text = kaynak_bildir.plain("[tıkla](https://kotu.example) @numancirpan <b>#12</b>")
    assert "](" not in text.replace("\\]", "") and "https://" not in text and "@numancirpan" not in text and "<b>" not in text.replace("\\<", "")


def test_sayfadaki_belge_degisince_yazilir():
    source = _source()
    before = {source.url: {"a": "Form 1", "b": "Form 2"}}
    results = {source.url: {"durum": SAME, "baglantilar": {"a": "Form 1", "c": "Form 2 yeni"}}}
    assert kaynak_bildir.link_changes([source], results, before) == [(source, ["Form 2"], ["Form 2 yeni"])]
    assert not kaynak_bildir.link_changes([source], results, {})


def test_yalniz_degisen_kaydin_metni_yenilenir():
    source, other = _source(), _record("https://ef.duzce.edu.tr/a", "baska")
    found = kaynak_bildir.find([source], {source.url: _result()}, _state())
    first, second = kaynak_bildir.updated_records([source.record, other], found, NOW)
    assert first["icerik"] == YENI and first["cekim_tarihi"] == "2027-01-04 08:17:00" and first["icerik_hash"] != "eski"
    assert first["baslik"] == source.record["baslik"] and second is other


def test_siteler_hic_acilmadiysa_durum_yazilmaz(tmp_path, monkeypatch):
    source = _source()
    monkeypatch.setattr(kaynak_bildir, "load_sources", lambda: [source])
    page = tmp_path / "sayfa.json"
    page.write_text(json.dumps({"sonuc": {source.url: {"durum": UNREAD, "neden": "x"}}}), encoding="utf-8")
    args = ["bildir", str(page), "--durum", str(tmp_path / "d.json"), "--ozet", str(tmp_path / "o.md"), "--cikti", str(tmp_path / "b")]
    assert kaynak_bildir.main(args) == 0 and not (tmp_path / "d.json").exists()


def test_bastan_sona_soru_ozet_ve_kapanan_konu(tmp_path, monkeypatch):
    source = _source()
    monkeypatch.setattr(kaynak_bildir, "load_sources", lambda: [source])
    monkeypatch.setattr(kaynak_bildir, "prepare_data", lambda findings, now: True)

    class Noon(datetime):  # tur 05.00'te baslar; test gece calisinca "bu turda okundu" denmiyordu
        @classmethod
        def now(cls, tz=None):
            return datetime(2027, 1, 11, 12, 0, tzinfo=tz)

    monkeypatch.setattr(kaynak_bildir, "datetime", Noon)
    page, state, out = tmp_path / "sayfa.json", tmp_path / "d.json", tmp_path / "b"
    args = ["bildir", str(page), "--durum", str(state), "--onceki", str(state), "--ozet", str(tmp_path / "o.md"), "--cikti", str(out), "--acik", "170"]
    page.write_text(json.dumps({"sonuc": {source.url: _result()}}), encoding="utf-8")
    kaynak_bildir.main(args)
    assert (out / "dal.txt").read_text().startswith("veri/kaynak-") and "Pazartesi" in (out / "konu.md").read_text(encoding="utf-8")
    assert "1 kaynak karşılaştırıldı: 0 aynı, 1 değişmiş, 0 kaldırılmış, 0 açılamadı" in (tmp_path / "o.md").read_text(encoding="utf-8")
    assert kaynak_bildir.main(["yapildi", str(state)]) == 0
    state.write_text(state.read_text(encoding="utf-8").replace('"konu": 0', '"konu": 170'), encoding="utf-8")
    page.write_text(json.dumps({"sonuc": {source.url: {"durum": SAME, "baglantilar": {}}}}), encoding="utf-8")
    kaynak_bildir.main(args)  # PR birlesti, fark kalmadi
    assert (out / "kapat.txt").read_text() == "170" and not json.loads(state.read_text(encoding="utf-8"))["sorulan"]


# --- bilgisayardaki is ---

def test_dosyalar_haftada_bir_programlar_gunde_bir(tmp_path):
    now = datetime(2027, 1, 4, 19, 0)
    assert dosya_karsilastir.due(tmp_path, now) == dosya_karsilastir.ALL
    dosya_karsilastir._save(tmp_path, {"dosya": now.isoformat(), "program": now.isoformat()})
    assert dosya_karsilastir.due(tmp_path, now + timedelta(hours=5)) == ""
    assert dosya_karsilastir.due(tmp_path, now + timedelta(hours=23)) == dosya_karsilastir.PROGRAM
    assert dosya_karsilastir.due(tmp_path, now + timedelta(days=7)) == dosya_karsilastir.ALL
    dosya_karsilastir._save(tmp_path, {"hata": (now + timedelta(days=7)).isoformat()})
    assert dosya_karsilastir.due(tmp_path, now + timedelta(days=7, hours=1)) == ""


@pytest.mark.parametrize("states, sent", [((SAME, SAME, CHANGED), True), ((UNREAD, UNREAD, SAME), False)])
def test_bilgisayar_sonucu_ayri_dala_gonderir(tmp_path, monkeypatch, states, sent):
    calls, pushed = [], []

    def compare(command, cwd, **_):
        calls.append((command[1:3], Path(cwd).name))
        Path(command[3]).write_text(json.dumps({"sonuc": {str(n): {"durum": state} for n, state in enumerate(states)}}), encoding="utf-8")
        return type("Done", (), {"returncode": 0})

    monkeypatch.setattr(dosya_karsilastir.subprocess, "run", compare)
    now = datetime(2027, 1, 4, 19, 0)
    run = lambda: dosya_karsilastir.run("dosya", lambda *_, **__: b"", tmp_path, lambda *args: pushed.append(args), False, now)  # noqa: E731
    if sent:
        assert run() == {SAME: 2, CHANGED: 1}
        assert pushed[0][:2] == ("kaynak-dosya", None) and list(pushed[0][2]) == ["dosya.json"]
        assert dosya_karsilastir.due(tmp_path, now + timedelta(hours=1)) == ""
    else:
        with pytest.raises(ValueError, match="cogu acilmadi"):
            run()
        assert not pushed and dosya_karsilastir.due(tmp_path, now + timedelta(hours=3)) == dosya_karsilastir.ALL
    assert calls == [(["pipeline/kaynak_karsilastir.py", "dosya"], "karsilastirma-klasoru")]
