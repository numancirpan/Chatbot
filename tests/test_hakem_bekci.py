"""Hakem bekcisi: dogru kosuyu secme, hata durumlari ve calisma klasorune dokunmadan gonderme (Ollama'siz)."""
import json
import subprocess

import pytest

from tests import hakem_bekci as hb

INFO = {"cevap_isi": "success", "dal": "olcum/x", "commit": "abc", "model": "m"}


def test_picks_finished_unscored_runs_oldest_first():
    infos = {
        "2026-12-28_1130_kosu-17": INFO,
        "2026-12-28_1500_kosu-18": {**INFO, "cevap_isi": "failure"},  # yarim kalan kosu
        "2026-12-29_1130_kosu-19": INFO,
        "2026-12-27_1130_kosu-9": INFO,
        "README.md": {},
    }
    runs = hb.pending_runs(list(infos), infos.get, {"rapor/kosu-19"})
    assert [number for number, *_ in runs] == [9, 17]


def test_rerun_of_a_run_uses_its_last_folder():
    infos = {"2026-12-28_1130_kosu-17": INFO, "2026-12-28_1200_kosu-17": {**INFO, "commit": "yeni"}}
    [(_, folder, info)] = hb.pending_runs(list(infos), infos.get, set())
    assert (folder, info["commit"]) == ("2026-12-28_1200_kosu-17", "yeni")


@pytest.mark.parametrize("errors,total,bad", [(0, 94, False), (1, 20, False), (2, 20, True), (1, 94, False), (2, 94, True)])
def test_error_limit(errors, total, bad):
    assert hb.too_many_errors(errors, total) is bad


def test_judging_resumes_and_retries_errors(tmp_path):
    rows, store, asked = [{"id": i} for i in "abc"], tmp_path / "s.jsonl", []
    store.write_text('{"id": "a", "sonuc": "dogru"}\n{"id": "b", "judge_error": "x"}\n{"id": "c", "son', encoding="utf-8")

    def judge(row):
        asked.append(row["id"])
        return {"id": row["id"], "sonuc": "eksik"}

    verdicts = hb.judge_all(rows, judge, store, "t", lambda: None)
    assert asked == ["b", "c"] and [v["sonuc"] for v in verdicts] == ["dogru", "eksik", "eksik"]
    hb.judge_all(rows, judge, store, "t", lambda: None)
    assert asked == ["b", "c"]


def test_stops_when_ollama_dies_midway(tmp_path):
    def dead():
        raise hb.HakemError("Ollama acilamadi")

    store = tmp_path / "s.jsonl"
    with pytest.raises(hb.HakemError):
        hb.judge_all([{"id": "a"}], lambda row: {"id": "a", "judge_error": "baglanti"}, store, "t", dead)
    assert "judge_error" not in store.read_text(encoding="utf-8")


def test_closed_ollama_without_install_does_not_judge(monkeypatch):
    monkeypatch.setattr(hb, "ollama_models", lambda url: None)
    monkeypatch.setattr(hb, "ollama_command", lambda: None)
    with pytest.raises(hb.HakemError, match="Ollama bulunamadi"):
        hb.ensure_ollama("http://x", "qwen")
    monkeypatch.setattr(hb, "ollama_models", lambda url: ["baska:1b"])
    with pytest.raises(hb.HakemError, match="ollama pull qwen"):
        hb.ensure_ollama("http://x", "qwen")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    def run(*args, cwd):
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    origin, work = tmp_path / "origin.git", tmp_path / "is"
    run("init", "-q", "--bare", "-b", "main", str(origin), cwd=tmp_path)
    run("init", "-q", "-b", "main", str(work), cwd=tmp_path)
    run("config", "user.name", "x", cwd=work)
    run("config", "user.email", "x@x", cwd=work)
    run("remote", "add", "origin", str(origin), cwd=work)
    (work / "a.txt").write_text("bir")
    run("add", "a.txt", cwd=work)
    run("commit", "-q", "-m", "ilk", cwd=work)
    run("push", "-q", "origin", "main", cwd=work)
    monkeypatch.setattr(hb, "ROOT", work)
    monkeypatch.setattr(hb, "WORK_DIR", tmp_path / "var")
    (tmp_path / "var").mkdir()
    return lambda *args: run(*args, cwd=work)


def test_push_leaves_open_work_untouched(repo):
    repo("checkout", "-q", "-b", "benim-dalim")
    (hb.ROOT / "a.txt").write_text("yarim kalan degisiklik")
    (hb.ROOT / "yeni.txt").write_text("hazirda")
    repo("add", "yeni.txt")
    before = (repo("status", "--porcelain"), repo("rev-parse", "HEAD"), repo("branch"))
    hb.push_report("rapor/kosu-17", {"data/reports/ö.json": "{}\n"}, "Rapor: koşu 17\n")
    assert (repo("status", "--porcelain"), repo("rev-parse", "HEAD"), repo("branch")) == before
    assert hb.remote_branches("rapor/kosu-*") == {"rapor/kosu-17"}
    hb.fetch("rapor/kosu-17")
    assert repo("log", "-1", "--format=%an|%s", "origin/rapor/kosu-17") == "Numan Çırpan|Rapor: koşu 17"
    assert repo("diff", "--name-only", "origin/main", "origin/rapor/kosu-17", "-z").strip("\0") == "data/reports/ö.json"


def test_failed_push_keeps_the_result_and_is_retried(repo, monkeypatch):
    calls = []
    monkeypatch.setattr(hb, "score", lambda *a: calls.append(1) or ({"data/reports/r.json": "{}"}, ["ozet"]))
    monkeypatch.setattr(hb, "load_expected", lambda *a: {})
    real_push = hb.push_report
    monkeypatch.setattr(hb, "push_report", lambda *a: (_ for _ in ()).throw(hb.HakemError("ag yok")))
    job = ("rapor/kosu-5", "koşu 5", {}, [{"report_name": "answer"}], ["siki"])
    with pytest.raises(hb.HakemError, match="yeniden denenecek"):
        hb.process(*job)
    monkeypatch.setattr(hb, "push_report", real_push)
    hb.process(*job)
    hb.process(*job)  # gonderilmis kosu yeniden puanlanmaz
    assert calls == [1] and hb.remote_branches("rapor/kosu-*") == {"rapor/kosu-5"}


def test_layer_three_is_scores_only():
    assert "heldout" in hb.SCORES_ONLY


def test_reference_file_is_readable():
    assert json.loads((hb.ROOT / "data" / "hakem_kiyas.json").read_text(encoding="utf-8"))["kararlar"]
