"""Kendiliginden veri cekme: liste denetimi, robots.txt, yonlendirme ve calisma klasorune dokunmama (agsiz)."""

import json
import subprocess

import pytest
import requests

from pipeline import bolum_cek, veri_istegi
from pipeline.veri_guvenlik import BlockedAddress, UniversitySession, allowed_url, check_departments
from tests import hakem_bekci as hb
from tests.test_hakem_bekci import no_status_page, repo  # noqa: F401

UNIT = "deneme_muhendisligi"


def listing(address="https://deneme.mf.duzce.edu.tr/sayfa/1a2b/staj", **extra):
    return {"bolumler": {UNIT: {"site": "deneme.mf.duzce.edu.tr", "kaynaklar": [
        {"adres": address, "baslik": "Deneme Mühendisliği - Staj", "konu": "staj", **extra}]}}}


def test_bugunku_liste_kurallara_uyuyor():
    assert check_departments({**bolum_cek.load_departments(), **bolum_cek.load_general()}) == []


@pytest.mark.parametrize("address", [
    "http://mm.mf.duzce.edu.tr/sayfa/1", "https://duzce.edu.tr.kotu.com/a", "https://kotu.com/duzce.edu.tr",
    "https://kotuduzce.edu.tr/a", "https://ebs.duzce.edu.tr/tr-TR/Bolum", "https://obs.duzce.edu.tr",
    "https://kullanici:sifre@mf.duzce.edu.tr/a", "https://mf.duzce.edu.tr:8080/a", "file:///C:/gizli.txt",
    "https://127.0.0.1/a", "https://mf.duzce.edu.tr\\@kotu.com/a", "https://mf.duzce.edu.tr/a b", "",
])
def test_izinli_olmayan_adres_listeye_giremez(address):
    assert not allowed_url(address)
    assert check_departments(listing(address)["bolumler"])


def test_listede_komut_ya_da_bilinmeyen_alan_olamaz():
    assert check_departments(listing()["bolumler"]) == []
    assert check_departments(listing(komut="del *")["bolumler"])
    assert check_departments({"../../x": listing()["bolumler"][UNIT]})
    assert check_departments({"--push": listing()["bolumler"][UNIT]})
    assert check_departments({UNIT: {**listing()["bolumler"][UNIT], "betik": "x.py"}})
    assert check_departments([]) and check_departments({})


class Site(requests.adapters.BaseAdapter):
    """Agin yerine gecer: adres -> (kod, basliklar, metin)."""

    def __init__(self, pages):
        super().__init__()
        self.pages, self.asked = pages, []

    def send(self, request, **kwargs):
        self.asked.append(request.url)
        code, headers, text = self.pages.get(request.url, (404, {}, ""))
        response = requests.Response()
        response.status_code, response.url, response.request = code, request.url, request
        response.headers.update(headers)
        response._content = text.encode("utf-8")
        response.raw = None
        return response

    def close(self):
        pass


def session(pages):
    site, opened = Site(pages), UniversitySession(sleep=lambda seconds: None)
    opened.mount("https://", site)
    opened.mount("http://", site)
    return opened, site


MM = "https://mm.mf.duzce.edu.tr"


def test_robots_yasagina_uyulur():
    opened, site = session({f"{MM}/robots.txt": (200, {}, "User-agent: *\nDisallow: /gizli"), f"{MM}/sayfa/1": (200, {}, "metin")})
    assert opened.get(f"{MM}/sayfa/1").text == "metin"
    with pytest.raises(BlockedAddress, match="izin vermiyor"):
        opened.get(f"{MM}/gizli/1")
    assert f"{MM}/gizli/1" not in site.asked and site.asked.count(f"{MM}/robots.txt") == 1


def test_robots_yoksa_serbest_okunamazsa_girilmez():
    opened, _ = session({f"{MM}/sayfa/1": (200, {}, "metin")})
    assert opened.get(f"{MM}/sayfa/1").text == "metin"
    opened, site = session({f"{MM}/robots.txt": (503, {}, ""), f"{MM}/sayfa/1": (200, {}, "metin")})
    with pytest.raises(BlockedAddress, match="okunamadi"):
        opened.get(f"{MM}/sayfa/1")
    assert f"{MM}/sayfa/1" not in site.asked


def test_baska_siteye_yonlendirme_izlenmez():
    opened, site = session({f"{MM}/sayfa/1": (302, {"location": "https://kotu.com/a"}, "")})
    with pytest.raises(BlockedAddress):
        opened.get(f"{MM}/sayfa/1")
    assert not any("kotu.com" in url for url in site.asked)


def test_tarayici_denetimli_oturumla_calisir():
    assert isinstance(bolum_cek.make_crawler().session, UniversitySession)


def test_bekleyen_istekler():
    branches = {"veri-istek/endustri", "veri-istek/eski", "veri-istek/../x", "veri-istek/A B", "main"}
    assert veri_istegi.waiting(branches, {"veri/eski"}) == ["veri-istek/endustri"]


# main'deki cekme betiginin yerine gecer: listeyi okur, veriyi ve raporu yazar.
FAKE_FETCH = '''
import json, sys, pathlib
units = json.loads(pathlib.Path("data/bolum_kaynaklari.json").read_text(encoding="utf-8"))
assert all(unit in {**units["bolumler"], **units.get("genel", {})} for unit in sys.argv[1:])
pathlib.Path("data/chunks.json").write_text(json.dumps(["yeni"]))
pathlib.Path("data/reports").mkdir(exist_ok=True)
for unit in sys.argv[1:]:
    if unit == "bozuk_bolum":
        raise SystemExit(1)
    pathlib.Path(f"data/reports/bolum_{unit}.md").write_text("Listede 1 kaynak, alınan 1, bakılması gereken 0.", encoding="utf-8")
'''


@pytest.fixture
def request_repo(repo):  # noqa: F811
    root = hb.ROOT
    (root / "pipeline").mkdir()
    (root / "data").mkdir()
    (root / "pipeline" / "bolum_cek.py").write_text(FAKE_FETCH, encoding="utf-8")
    for name in ("knowledge_base", "chunks", "belge_etiketleri", "bolum_kaynaklari"):
        (root / "data" / f"{name}.json").write_text("[]")
    repo("add", ".")
    repo("commit", "-q", "-m", "main")
    repo("push", "-q", "origin", "main")

    def ask(name, request, sources, code=None):
        repo("checkout", "-q", "-b", f"veri-istek/{name}")
        (root / "data" / "veri_istegi.json").write_text(json.dumps(request))
        (root / "data" / "bolum_kaynaklari.json").write_text(json.dumps(sources, ensure_ascii=False), encoding="utf-8")
        if code:
            (root / "pipeline" / "bolum_cek.py").write_text(code)
        repo("add", ".")
        repo("commit", "-q", "-m", "istek")
        repo("push", "-q", "origin", f"veri-istek/{name}")
        repo("checkout", "-q", "main")

    return repo, ask


def test_istek_cekilir_sonuc_dala_gider_calisma_klasoru_degismez(request_repo):
    repo, ask = request_repo  # noqa: F811
    # Istek dalindaki kod calisirsa test duser: calisan her zaman main'deki betik.
    ask("endustri", {"bolumler": [UNIT]}, listing(), code="raise SystemExit('istek dalindaki kod calisti')")
    (hb.ROOT / "a.txt").write_text("yarim kalan degisiklik")
    before = (repo("status", "--porcelain"), repo("rev-parse", "HEAD"), repo("branch"))
    attempts = {}
    hb.fetch_requested_data(attempts)
    hb.fetch_requested_data(attempts)  # yapilmis istek yeniden yapilmaz
    assert attempts == {"veri-istek/endustri": 1}
    assert (repo("status", "--porcelain"), repo("rev-parse", "HEAD"), repo("branch")) == before
    hb.fetch("veri/endustri")
    assert hb.show_json("origin/veri/endustri", "data/chunks.json") == ["yeni"]
    assert hb.show_json("origin/veri/endustri", "data/bolum_kaynaklari.json") == listing()
    changed = repo("diff", "--name-only", "origin/main", "origin/veri/endustri").splitlines()
    assert sorted(changed) == ["data/bolum_kaynaklari.json", "data/chunks.json", f"data/reports/bolum_{UNIT}.md"]
    assert not (hb.WORK_DIR / "veri-klasoru").exists()


@pytest.mark.parametrize("request_data,sources", [
    ({"bolumler": [UNIT]}, listing("https://kotu.com/a")),
    ({"bolumler": ["baska_bolum"]}, listing()),
    ({"bolumler": []}, listing()),
    ({"komut": "x"}, listing()),
])
def test_kurala_uymayan_istek_calismaz_ve_bekci_surer(request_repo, monkeypatch, capsys, request_data, sources):
    _, ask = request_repo
    ask("kotu", request_data, sources)
    run = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: run(*a, **k) if a[0][0] == "git" else pytest.fail("betik calisti"))
    attempts = {}
    for _ in range(hb.MAX_ATTEMPTS + 2):
        hb.fetch_requested_data(attempts)
    assert attempts == {"veri-istek/kotu": hb.MAX_ATTEMPTS}
    assert "UYARI veri istegi" in capsys.readouterr().out
    assert hb.remote_branches("veri/*") == set()


def test_elle_cekme_ayri_klasorde_calisir_acik_dala_dokunmaz(request_repo, monkeypatch, tmp_path):
    """Telefondan verilen tek komut: hazirlik dali ayri klasore acilir, hakem penceresinin klasoru ve dali degismez."""
    repo, _ = request_repo  # noqa: F811
    main_folder = hb.ROOT
    (main_folder / "a.txt").write_text("yarim kalan degisiklik")
    before = (repo("status", "--porcelain"), repo("rev-parse", "HEAD"), repo("branch", "--show-current"))
    folder = tmp_path / "cekim"
    repo("branch", "cekim")
    repo("worktree", "add", "-q", str(folder), "cekim")
    (folder / "data" / "bolum_kaynaklari.json").write_text(json.dumps(listing(), ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(hb, "ROOT", folder)
    monkeypatch.setattr(hb, "WORK_DIR", folder / "var")
    branch, failed = veri_istegi.fetch_here(folder, hb.git, folder / "var", hb.push_files)
    assert failed == []
    # Hakem ayni anda kendi klasorunden rapor gonderebiliyor
    monkeypatch.setattr(hb, "ROOT", main_folder)
    monkeypatch.setattr(hb, "WORK_DIR", tmp_path / "var")
    hb.push_report("rapor/kosu-30", {"r.md": "x"}, "Rapor")
    assert (repo("status", "--porcelain"), repo("rev-parse", "HEAD"), repo("branch", "--show-current")) == before
    hb.fetch(branch)
    assert hb.show_json(f"origin/{branch}", "data/chunks.json") == ["yeni"]
    assert hb.remote_branches("rapor/*") == {"rapor/kosu-30"}


def _by_hand(repo, folder, monkeypatch, sources):
    repo("branch", "cekim")
    repo("worktree", "add", "-q", str(folder), "cekim")
    (folder / "data" / "bolum_kaynaklari.json").write_text(json.dumps(sources, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(hb, "ROOT", folder)
    monkeypatch.setattr(hb, "WORK_DIR", folder / "var")
    monkeypatch.setattr(veri_istegi, "PUSH_WAIT", 0)


def _three_lists():
    one = listing()["bolumler"][UNIT]
    return {"bolumler": {UNIT: one, "bozuk_bolum": one}, "genel": {"universite": {"ad": "Düzce Üniversitesi", "kaynaklar": one["kaynaklar"]}}}


def test_bir_bolum_cekilemezse_otekiler_ve_universite_sayfalari_gonderilir(request_repo, monkeypatch, tmp_path, capsys):
    repo, _ = request_repo  # noqa: F811
    _by_hand(repo, tmp_path / "cekim", monkeypatch, _three_lists())
    pushes = []

    def push_files(branch, base, files, message):
        pushes.append(message)
        if len(pushes) == 1:
            raise hb.HakemError("ag koptu")  # sonraki gonderim bunu da tasir
        hb.push_files(branch, base, files, message)

    branch, failed = veri_istegi.fetch_here(tmp_path / "cekim", hb.git, tmp_path / "cekim" / "var", push_files)
    assert failed == ["bozuk_bolum"] and len(pushes) == 2
    hb.fetch(branch)
    files = repo("ls-tree", "-r", "--name-only", f"origin/{branch}").splitlines()
    assert f"data/reports/bolum_{UNIT}.md" in files and "data/reports/bolum_universite.md" in files
    assert "bozuk_bolum cekilemedi" in capsys.readouterr().out


def test_her_bolumden_sonra_ayni_dala_gonderilir(request_repo, monkeypatch, tmp_path):
    repo, _ = request_repo  # noqa: F811
    _by_hand(repo, tmp_path / "cekim", monkeypatch, _three_lists())
    branch, _ = veri_istegi.fetch_here(tmp_path / "cekim", hb.git, tmp_path / "cekim" / "var", hb.push_files)
    hb.fetch(branch)
    assert repo("log", "--format=%s", f"cekim..origin/{branch}").splitlines() == [f"Veri: {UNIT}, universite", f"Veri: {UNIT}"]


def test_genel_liste_de_denetlenir():
    sources = _three_lists()
    assert check_departments(veri_istegi.all_lists(sources)) == []
    sources["genel"]["universite"]["kaynaklar"] = [{"adres": "https://kotu.com/a", "baslik": "x", "konu": "burs"}]
    assert check_departments(veri_istegi.all_lists(sources))
    assert veri_istegi.all_lists({"bolumler": [], "genel": {}}) == {}
