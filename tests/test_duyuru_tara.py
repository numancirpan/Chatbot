"""Sabah duyuru taramasi (pipeline/duyuru_tara.py). Ag yok: sayfalar sitelerin 30 Aralik 2026'daki kalibinda yazildi."""

import json
from datetime import datetime, timedelta, timezone

import pytest
import requests

from core.bolumler import departments
from pipeline import duyuru_tara as tara
from pipeline.veri_guvenlik import allowed_url

NOW = datetime(2026, 12, 30, 3, 17, tzinfo=timezone.utc)
SITE = {"site": "im.mf.duzce.edu.tr", "ad": "İnşaat Mühendisliği", "bolumler": ["insaat_muhendisligi"]}
BASE = "https://im.mf.duzce.edu.tr"


def listing(*items, cards=1):
    """items: (kod, baslik, gun). Ustte kesik baslikli kartlar, altta tam liste; ikisinde de ayni duyuru."""
    card = "".join(
        f'<li><article class="news"><a class="news-title" href="/duyuru/{code}/x">{title[:12]}…</a>'
        f'<time class="date" datetime="{day}">{day}</time></article></li>' for code, title, day in items[:cards])
    rows = "".join(
        f'<li class="event-single"><time datetime="{day}"><span>2026</span></time><div class="content">'
        f'<a href="/duyuru/{code}/x"><span class="sr-only">24 Aralık 2026: </span>{title}\ufeff</a></div></li>'
        for code, title, day in items)
    return f'<html><body><nav><li><a href="/sayfa/1/x">Menü</a></li></nav><main><ul>{card}</ul><ul>{rows}</ul></main></body></html>'


def detail(title="Final Programı", day="2026-12-28", body="<p>Program ektedir.</p>"):
    return (f'<html><main><h1>Duyuru</h1><article aria-label="{title}"><h2>{title}</h2><div><time datetime="{day}">'
            f'{day}</time><div>{body}</div></div></article></main></html>')


class FakeSession:
    def __init__(self, pages):
        self.pages, self.asked = pages, []

    def get(self, url, **_):
        self.asked.append(url.removeprefix(BASE))
        page = self.pages.get(url.removeprefix(BASE))
        if isinstance(page, Exception):
            raise page
        response = requests.Response()
        response.status_code = 200 if page is not None else 404
        response._content = (page or "yok").encode("utf-8")
        response.url = url
        return response


def scan(pages, previous=None, now=NOW, **kwargs):
    session = FakeSession(pages)
    return tara.scan([SITE], previous or {}, session, now, **kwargs), session


def items(data):
    return {item["kod"]: item for item in data["siteler"][0]["duyurular"]}


def test_yeni_duyuru_basligi_tarihleri_metni_ve_ekiyle_gelir():
    body = '<p>Sınavlar <strong>4 Ocak</strong>\'ta başlar.<br>Kimlik zorunludur.</p><p><a href="https://content.duzce.edu.tr/file/abc">Program (PDF)</a></p>'
    data, _ = scan({"/duyurular": listing(("a1e9", "Güz Final Programı (Revize)", "2026-12-24")), "/duyuru/a1e9/x": detail("Güz Final Programı (Revize)", body=body)})
    item = items(data)["a1e9"]
    assert item["baslik"] == "Güz Final Programı (Revize)"
    assert (item["yayin"], item["guncelleme"]) == ("2026-12-24", "2026-12-28")
    assert item["metin"] == "Sınavlar 4 Ocak'ta başlar.\nKimlik zorunludur.\nProgram (PDF)"
    assert item["ekler"] == [{"ad": "Program (PDF)", "adres": "https://content.duzce.edu.tr/file/abc"}]
    assert item["adres"] == f"{BASE}/duyuru/a1e9/x"


def test_liste_tarihi_ayni_kalsa_da_guncelleme_yakalanir():
    pages = {"/duyurular": listing(("7c69", "Final Programı", "2026-12-22")), "/duyuru/7c69/x": detail(day="2026-12-22")}
    first, _ = scan(pages)
    later = NOW + timedelta(days=1)
    same, _ = scan(pages, first, later)
    assert items(same)["7c69"]["son_degisme"] == items(first)["7c69"]["son_degisme"]

    changed, _ = scan({**pages, "/duyuru/7c69/x": detail(day="2026-12-31")}, first, later)
    item = items(changed)["7c69"]
    assert item["guncelleme"] == "2026-12-31" and item["son_degisme"] == later.isoformat(timespec="seconds")
    assert item["ilk_gorulme"] == items(first)["7c69"]["ilk_gorulme"]
    assert "### Güncellenen: 1" in tara.report(first, changed) and "### Güncellenen: 0" in tara.report(first, same)


def test_baslikla_birlikte_adres_degisince_ayni_duyuru_sayilir():
    first, _ = scan({"/duyurular": listing(("a1", "Program", "2026-12-20")), "/duyuru/a1/x": detail("Program")})
    page = listing(("a1", "Program (Revize)", "2026-12-20")).replace("/duyuru/a1/x", "/duyuru/a1/revize")
    data, _ = scan({"/duyurular": page, "/duyuru/a1/revize": detail("Program (Revize)")}, first, NOW + timedelta(days=1))
    assert [item["adres"] for item in data["siteler"][0]["duyurular"]] == [f"{BASE}/duyuru/a1/revize"]


def test_kaldirilan_cikar_ikinci_sayfaya_dusen_kalir():
    pages = {f"/duyuru/{code}/x": detail() for code in ("e1", "k1", "y1")}
    first, _ = scan({"/duyurular": listing(("k1", "Kaldırılacak", "2026-12-20"), ("e1", "Eski", "2026-12-01")), **pages})
    data, _ = scan({"/duyurular": listing(("y1", "Yeni", "2026-12-29"), ("b1", "Başka", "2026-12-10")), **pages}, first, NOW + timedelta(days=1))
    assert set(items(data)) == {"y1", "b1", "e1"}
    assert "### Listeden çıkan: 1" in tara.report(first, data)


def test_kisi_listesinin_metni_yazilmaz_basligi_kalir():
    rows = "".join(f"<tr><td>{i}</td><td>{name}</td></tr>" for i, name in enumerate(
        ["Ayşe YILMAZ", "MEHMET CAN DEMİR", "Zeynep ŞAHİN", "ALİ K***", "Fatma Nur ÖZTÜRK"], 1))
    data, _ = scan({"/duyurular": listing(("d1", "Laboratuvar Grupları", "2026-12-13")), "/duyuru/d1/x": detail("Laboratuvar Grupları", body=f"<table>{rows}</table>")})
    item = items(data)["d1"]
    assert item["kisi_listesi"] is True and item["metin"] == "" and item["baslik"] == "Laboratuvar Grupları"
    assert "YILMAZ" not in json.dumps(data, ensure_ascii=False)


@pytest.mark.parametrize("lines, expected", [
    (["Sınav programına ilişkin talepler için Arş. Gör. Ayşe YILMAZ ile görüşün.", "Prof. Dr. Ali DEMİR"], False),
    (["SINAV KURALLARI", "FİNAL PROGRAMI", "YAZ OKULU"], False),
    ([f"2110{i:05d}" for i in range(5)], True),
    ([f"{i}. Ayşe YILMAZ" for i in range(1, 6)], True),
])
def test_tek_tek_gecen_hoca_adi_liste_sayilmaz(lines, expected):
    assert tara.person_list(lines) is expected


def test_site_acilmazsa_eski_duyurular_durur_oteki_site_etkilenmez():
    pages = {"/duyurular": listing(("a1", "Program", "2026-12-20")), "/duyuru/a1/x": detail()}
    first, _ = scan(pages)
    data, _ = scan({"/duyurular": requests.ConnectTimeout("zaman asimi")}, first, NOW + timedelta(days=1))
    state = data["siteler"][0]
    assert [item["kod"] for item in state["duyurular"]] == ["a1"]
    assert "ConnectTimeout" in state["hata"] and state["son_okuma"] == first["siteler"][0]["son_okuma"]


def test_sayfa_kalibi_degisirse_duyurular_silinmez_hata_yazilir():
    first, _ = scan({"/duyurular": listing(("a1", "Program", "2026-12-20")), "/duyuru/a1/x": detail()})
    data, _ = scan({"/duyurular": "<html><div>Yeni tasarım</div></html>"}, first, NOW + timedelta(days=1))
    assert items(data).keys() == {"a1"} and "PageChanged" in data["siteler"][0]["hata"]


def test_duyurunun_sayfasi_okunamazsa_eski_metni_kalir_sonra_tamamlanir():
    pages = {"/duyurular": listing(("a1", "Program", "2026-12-20")), "/duyuru/a1/x": detail(body="<p>Metin</p>")}
    first, _ = scan(pages)
    data, _ = scan({"/duyurular": pages["/duyurular"]}, first, NOW + timedelta(days=1))
    assert items(data)["a1"]["metin"] == "Metin"
    only_title, _ = scan({"/duyurular": pages["/duyurular"]})
    assert items(only_title)["a1"]["metin"] == "" and items(only_title)["a1"]["guncelleme"] == "2026-12-20"


def test_sabah_okunan_site_ikinci_denemede_yeniden_okunmaz():
    pages = {"/duyurular": listing(("a1", "Program", "2026-12-20")), "/duyuru/a1/x": detail()}
    first, _ = scan(pages)
    _, session = scan(pages, first, NOW + timedelta(hours=1))
    assert session.asked == []
    _, session = scan(pages, first, NOW + timedelta(hours=1), force=True)
    assert session.asked == ["/duyurular", "/duyuru/a1/x"]


def test_eski_duyuru_yeniden_acilmaz_cok_eski_alinmaz():
    pages = {"/duyurular": listing(("y1", "Yeni", "2026-12-20"), ("e1", "Eylül", "2026-09-10"), ("s1", "Sabitlenmiş", "2022-10-11")),
             "/duyuru/y1/x": detail(), "/duyuru/e1/x": detail(day="2026-09-10")}
    first, session = scan(pages)
    assert set(items(first)) == {"y1", "e1"} and "/duyuru/s1/x" not in session.asked
    _, session = scan(pages, first, NOW + timedelta(days=1))
    assert session.asked == ["/duyurular", "/duyuru/y1/x"]


def test_ekran_okuyucu_yazisi_metne_ve_ek_adina_karismaz():
    hidden = '<span class="sr-only">(yeni sekmede açılır)</span>'
    body = f'<p>Bilgi: <a href="mailto:a@b.c">a@b.c{hidden}</a> yazın. <a href="https://x.duzce.edu.tr/f">Form (yeni sekmede açılır)</a></p>'
    detail = tara.parse_detail(f'<article><h2>Başlık</h2><time datetime="2026-12-28"></time>{body}</article>', "https://bm.mf.duzce.edu.tr/duyuru/1/x")
    assert detail["metin"] == "Bilgi: a@b.c yazın. Form"
    assert detail["ekler"] == [{"ad": "Form", "adres": "https://x.duzce.edu.tr/f"}]


def test_yalniz_https_baglantilar_alinir():
    body = '<a href="javascript:alert(1)">a</a><a href="http://eski.site">b</a><a href="/sayfa/1/x">Kurallar</a><a href="/sayfa/1/x">yine</a>'
    assert tara.parse_detail(detail(body=body), f"{BASE}/duyuru/a1/x")["ekler"] == [{"ad": "Kurallar", "adres": f"{BASE}/sayfa/1/x"}]


def test_site_listesi_duzgun():
    sites = tara.load_sites()
    assert len({site["site"] for site in sites}) == len(sites) == 9
    known = departments()
    for site in sites:
        assert allowed_url(f"https://{site['site']}/duyurular") and site["ad"] and site["bolumler"]
        for unit in site["bolumler"]:  # kaynak listesindeki bolumse sitesi de ayni olmali
            if unit in known and len(site["bolumler"]) == 1:
                assert known[unit]["site"] == site["site"]
