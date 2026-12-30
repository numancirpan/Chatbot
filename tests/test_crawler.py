"""Crawler'in sayfa okuma kurallari: menu temizligi, baslik, kesmeme. Ag gerekmez."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))

import crawler  # noqa: E402
from bs4 import BeautifulSoup  # noqa: E402

PAGE = """
<html><head><title>Staj Bilgilendirme | Düzce Üniversitesi</title></head>
<body>
  <div class="site-header"><a href="/">Anasayfa</a> Duyurular İletişim bağlantıları burada</div>
  <div class="sidebar-menu">
    <ul><li>Eğitim-Öğretim Faaliyetleri<ul>
      <li>E-Posta Sorgulama ve Öğrenme</li><li>Harç Ücretleri ve ödeme bilgileri</li>
    </ul></li></ul>
  </div>
  <div id="content">
    <h1>İşletmede Mesleki Eğitim ve Staj</h1>
    <p>Staj, lisans ve ön lisans programlarında 20-30 iş günü arasında yapılır.</p>
    <ul><li>Bilgisayar Mühendisliği stajı her biri 25 iş günü olan iki stajdır.</li></ul>
    <p>Yönerge için <a href="/File/GetFile/abc">tıklayınız</a></p>
  </div>
  <div class="footer-links">Gizlilik politikası ve diğer alt bilgi metinleri</div>
</body></html>
"""


def test_html_text_drops_menus_and_keeps_content():
    text = crawler.html_text(PAGE)
    assert "20-30 iş günü" in text and "25 iş günü" in text
    for noise in ("E-Posta Sorgulama", "Harç Ücretleri", "Anasayfa", "Gizlilik politikası"):
        assert noise not in text


def test_html_text_keeps_a_short_answer_after_a_question():
    page = """<main><p>2. İki dersi ve stajı kalan öğrenci sınava girebilir mi?</p><p>Giremez.</p>
    <p>3. Tek dersi kalan öğrenci sınava girebilir mi?</p><p>Bölüm başkanlığına başvurarak girebilir.</p>
    <p>Kısa satır</p></main>"""
    assert crawler.html_text(page).split("\n\n") == [
        "2. İki dersi ve stajı kalan öğrenci sınava girebilir mi? Giremez.",
        "3. Tek dersi kalan öğrenci sınava girebilir mi?",
        "Bölüm başkanlığına başvurarak girebilir.",
    ]


def test_html_title_prefers_h1_then_title():
    assert crawler.html_title(PAGE) == "İşletmede Mesleki Eğitim ve Staj"
    no_h1 = PAGE.replace("<h1>İşletmede Mesleki Eğitim ve Staj</h1>", "")
    assert crawler.html_title(no_h1) == "Staj Bilgilendirme"  # site adi soneki atilir


def test_link_title_uses_sentence_for_generic_link_text():
    soup = BeautifulSoup(PAGE, "html.parser")
    link = soup.find("a", href="/File/GetFile/abc")
    assert crawler.link_title(link) == "Yönerge"
    named = BeautifulSoup('<p><a href="x.pdf">Staj Uygulama Yönergesi</a></p>', "html.parser").a
    assert crawler.link_title(named) == "Staj Uygulama Yönergesi"


def test_long_documents_are_not_cut_at_15000():
    assert crawler.MAX_TEXT_CHARS >= 200_000


# --- Tarama guvenligi: atlanan baglantilarin nedeni, son katmandaki belgeler, eski kayitlarin korunmasi


def _offline_crawler(previous=None):
    """Ag ve dosya okumadan, yalniz kurallari denemek icin crawler nesnesi."""
    c = crawler.AdvancedUniversityCrawler.__new__(crawler.AdvancedUniversityCrawler)
    c.config = {"merkezi_mevzuat": ["https://www.duzce.edu.tr/sayfa/a7b8/universitemiz-mevzuati"]}
    c.rules = {"exclude_exact_urls": [], "exclude_url_contains": [], "exclude_host_path_contains": {}}
    c.results, c.failed_urls, c.kept_records = [], [], []
    c.visited_urls, c.link_titles, c.fetch_errors = set(), {}, {}
    c.link_log = []
    c.previous_data = previous or {}
    c.base_urls = c._extract_base_urls()
    c.seed_urls = c._extract_seed_urls()
    c.seed_hosts = c._extract_seed_hosts()
    c.allowed_document_hosts = {"cdn.duzce.edu.tr", "panel.duzce.edu.tr"}
    c.focus_keywords = ["mevzuat", "staj"]
    c.exclude_keywords = ["personel"]
    return c


def test_baglanti_karari_nedeniyle_kaydedilir():
    c = _offline_crawler()
    source = "https://www.duzce.edu.tr/sayfa/a7b8/universitemiz-mevzuati"
    assert c._link_decision("https://cdn.duzce.edu.tr/File/GetFile/abc", source) == (True, "belge")
    assert c._link_decision("https://baska.example.com/x.pdf", source) == (False, "belge_sunucusu_izinli_degil")
    assert c._link_decision("https://www.duzce.edu.tr/sayfa/1/personel", source) == (False, "dislanan_kelime")
    assert c._link_decision("https://www.duzce.edu.tr/sayfa/2/haberler", source) == (False, "odak_kelime_yok")
    assert c._link_decision("mailto:a@b.c", source) == (False, "http_degil")


def test_son_katmandaki_sayfanin_belgeleri_alinir(monkeypatch):
    c = _offline_crawler()
    page = '<a href="https://cdn.duzce.edu.tr/File/GetFile/y1">Yönetmelik</a><a href="/sayfa/9/staj-sss">SSS</a>'
    monkeypatch.setattr(c, "_fetch", lambda url: page)
    processed = []

    def fake_process(url, category):
        processed.append(url)
        c.visited_urls.add(url)
        kind = "pdf" if "GetFile" in url else "html"
        return {"url": url, "icerik_tipi": kind}

    monkeypatch.setattr(c, "process_url", fake_process)
    c._crawl("https://www.duzce.edu.tr/sayfa/a7b8/universitemiz-mevzuati", "merkezi_mevzuat", depth=2, max_depth=2)
    assert "https://cdn.duzce.edu.tr/File/GetFile/y1" in processed  # belge alindi
    assert "https://www.duzce.edu.tr/sayfa/9/staj-sss" not in processed  # sayfa derinlik sinirinda
    assert any(reason == "derinlik_siniri" for *_, reason in c.link_log)


def test_alinamayan_ve_bulunamayan_eski_kayit_korunur():
    previous = {
        "https://cdn.duzce.edu.tr/File/GetFile/a": {"url": "https://cdn.duzce.edu.tr/File/GetFile/a", "icerik": "eski a"},
        "https://cdn.duzce.edu.tr/File/GetFile/b": {"url": "https://cdn.duzce.edu.tr/File/GetFile/b", "icerik": "eski b"},
        "https://bm.mf.duzce.edu.tr/sayfa/1/staj": {"url": "https://bm.mf.duzce.edu.tr/sayfa/1/staj", "icerik": "eski staj"},
    }
    c = _offline_crawler(previous)
    c.results = [{"url": "https://bm.mf.duzce.edu.tr/sayfa/1/staj", "icerik": "yeni staj"}]
    c.visited_urls = {"https://cdn.duzce.edu.tr/File/GetFile/a", "https://bm.mf.duzce.edu.tr/sayfa/1/staj"}
    c.fetch_errors = {"https://cdn.duzce.edu.tr/File/GetFile/a": "PDF: ConnectTimeout: zaman asimi"}
    c.keep_previous_records()
    kept = {r["url"]: r for r in c.kept_records}
    assert set(kept) == {"https://cdn.duzce.edu.tr/File/GetFile/a", "https://cdn.duzce.edu.tr/File/GetFile/b"}
    assert kept["https://cdn.duzce.edu.tr/File/GetFile/a"]["korunma_nedeni"].startswith("PDF: ConnectTimeout")
    assert kept["https://cdn.duzce.edu.tr/File/GetFile/b"]["korunma_nedeni"].startswith("bulunamadi")
    assert all(r["durum"] == "onceki_kayit" and r["icerik"].startswith("eski") for r in kept.values())
    report = c.report_markdown()
    assert "Onceki haliyle korunan kayitlar (2)" in report and "ConnectTimeout" in report


def test_sert_dusus_algilanir():
    sys.path.insert(0, str(ROOT / "pipeline"))
    import refresh_data

    assert refresh_data.drop_is_sharp(180, 69)
    assert not refresh_data.drop_is_sharp(180, 150)
    assert not refresh_data.drop_is_sharp(0, 10)


def test_veri_yenileme_fark_tablosunu_yazar(tmp_path, monkeypatch):
    """Tarama adimlari atlanarak betigin sonu denenir: fark tablosu ayni surecte yazilmali."""
    import shutil

    sys.path.insert(0, str(ROOT / "pipeline"))
    import refresh_data

    data = tmp_path / "data"
    data.mkdir()
    for name in refresh_data.DATA_FILES:
        shutil.copy2(ROOT / "data" / name, data / name)
    monkeypatch.setattr(refresh_data, "DATA", data)
    monkeypatch.setattr(refresh_data, "BACKUP", data / "onceki")
    monkeypatch.setattr(refresh_data, "REPORTS", data / "reports")
    monkeypatch.setattr(refresh_data, "run", lambda *args: None)

    assert refresh_data.main([]) == 0
    report = (data / "reports" / "veri_farki.md").read_text(encoding="utf-8")
    assert report.strip()


def test_ikili_dosya_metin_sayilmaz():
    from core.text import looks_binary

    ole = "\ufffd\ufffd\x11\u0871\x1a\ufffd" + "\x00" * 40 + "Excel sayfasi"
    assert looks_binary(ole)
    assert looks_binary("PK\x03\x04\x14\x00\x06\x00" + "x" * 100)
    assert looks_binary("Personel Hizmetleri " + "\x8e\x95\x92\x9d\x92\x9b\x96" * 30)
    assert not looks_binary("MADDE 20 – (1) Bütünleme sınavı, yarıyıl sonu sınavından sonra yapılır.\n" * 20)
    assert not looks_binary("")


def test_kapsam_disi_baslik():
    import smart_chunker as sc
    ex = sc.load_title_exclusions()
    assert sc.is_out_of_scope("Düzce Üniversitesi Sağlık Araştırma ve Uygulama Merkezi Yoğun Bakımlar Yönergesi", ex)
    assert sc.is_out_of_scope("Düzce Üniversitesi Güvenlik Yönergesi", ex)
    assert not sc.is_out_of_scope("Düzce Üniversitesi Lisans Eğitim-Öğretim ve Sınav Yönetmeliği", ex)
    assert not sc.is_out_of_scope("2026-2027 Eğitim-Öğretim Yılı Akademik Takvimi", ex)
    assert not sc.is_out_of_scope("Düzce Üniversitesi Yemek Bursu Yönergesi", ex)


def test_akademik_takvim_yili():
    import smart_chunker as sc
    assert sc.calendar_start_year("2024-2025 Eğitim-Öğretim Yılı Akademik Takvimi") == 2024
    assert sc.calendar_start_year("2025-2026 Eğitim-Öğretim Yılı Tıp Fakültesi Akademik Takvimi") == 2025
    assert sc.calendar_start_year("Akademik Takvim") is None
    assert sc.calendar_start_year("2025 26 Guz Final Sinav Programi") is None
    assert sc.category_from_content("https://x/file/1", "belge_pdf", "2026-2027 Eğitim-Öğretim Yılı Akademik Takvimi", "Yatay geçiş başvuruları") == "akademik_takvim"


def test_harfi_dusmus_ogrenci_islemleri_adresi_izlenir():
    from pipeline import crawler

    c = _offline_crawler()
    c.focus_keywords = list(crawler.FOCUS_KEYWORDS)
    c.seed_hosts = set(c.seed_hosts) | {"bm.mf.duzce.edu.tr"}
    source = "https://bm.mf.duzce.edu.tr/"
    url = "https://bm.mf.duzce.edu.tr/sayfa/5910/lsans-ogrenci-slemleri-ve-letisimi"
    assert c._link_decision(url, source) == (True, "odak_kelime")
