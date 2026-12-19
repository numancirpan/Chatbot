import json

from pipeline.data_diff import academic_years, compare, to_markdown


def _write(folder, kb, chunks):
    folder.mkdir()
    (folder / "knowledge_base.json").write_text(json.dumps(kb), encoding="utf-8")
    (folder / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")


def test_academic_years_counts_only_consecutive_years():
    texts = ["2025-2026 akademik takvimi", "2026 – 2027 güz", "2020-2024 arası", "yok"]
    assert academic_years(texts) == {"2025-2026": 1, "2026-2027": 1}


def test_compare_finds_added_removed_and_changed_pages(tmp_path):
    _write(
        tmp_path / "old",
        [{"url": "a", "icerik_hash": "1"}, {"url": "b", "icerik_hash": "1"}],
        [{"content": "2025-2026 takvim"}],
    )
    _write(
        tmp_path / "new",
        [{"url": "a", "icerik_hash": "2"}, {"url": "c", "icerik_hash": "1"}],
        [{"content": "2026-2027 takvim"}, {"content": "x"}],
    )
    diff = compare(tmp_path / "old", tmp_path / "new")
    assert diff["added"] == ["c"]
    assert diff["removed"] == ["b"]
    assert diff["changed"] == ["a"]
    assert diff["chunks"] == {"old": 1, "new": 2}
    assert diff["years_new"] == {"2026-2027": 1}

    report = to_markdown(diff)
    assert "| Chunk | 1 | 2 |" in report
    assert "| 2026-2027 | 0 | 1 |" in report


def test_compare_tolerates_missing_files(tmp_path):
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    diff = compare(tmp_path / "old", tmp_path / "new")
    assert diff["pages"] == {"old": 0, "new": 0}
