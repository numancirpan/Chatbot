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
