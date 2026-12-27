"""Okuyarak puanlama araci (tests/hakem_okuma.py): modelsiz, agsiz."""
import json

import pytest

from tests import hakem_okuma as ho


def _row(id_, answer="Cevap", evidence="Staj süresi toplam 25 iş günüdür.", behavior="answer"):
    return {
        "id": id_, "question": f"{id_} sorusu?", "turns": [f"{id_} sorusu?"], "behavior": behavior,
        "behavior_text": "Kanıta dayanır.", "answer": answer, "evidence": evidence,
        "flags": ["no_answer"], "source_hit": False, "grounded": True, "double_verified": True, "unsupported": [],
    }


def _key(*rows):
    return ho.prepare({"report_name": "answer", "program_scope": "bilgisayar_muhendisligi", "rows": list(rows)}, {})


def _decision(sonuc, alinti="Staj süresi toplam 25 iş günüdür"):
    return {"dayanakli": sonuc == "dogru", "sonuc": sonuc, "alinti": alinti, "neden": "x"}


def test_packet_hides_previous_verdicts_and_question_id():
    text = "\n".join(ho.packet_records(_key(_row("staj_001"))))
    assert "SORU: staj_001 sorusu?" in text
    for hidden in ("double_verified", "grounded", "no_answer", "source_hit"):
        assert hidden not in text
    assert "######## 001" in text


def test_expected_answer_is_added_when_given():
    key = ho.prepare({"report_name": "p", "rows": [_row("mk01")]}, {"mk01": "Önceki dönem."})
    assert "BEKLENEN CEVAP: Önceki dönem." in ho.packet_records(key)[0]


def test_quote_must_be_in_evidence():
    key = _key(_row("a"))
    assert ho.check_decisions(key, {"001": _decision("dogru", "STAJ SÜRESİ,  toplam 25")}, ["001"]) == []
    assert ho.check_decisions(key, {"001": _decision("dogru", "30 iş günü")}, ["001"]) == ["001: alinti kanitta yok"]
    assert ho.check_decisions(key, {"001": _decision("dogru", "")}, ["001"]) == ["001: alinti bos"]
    assert ho.check_decisions(key, {"001": _decision("bulunamadi", "")}, ["001"]) == []


def test_missing_and_invalid_decisions_are_reported():
    key = _key(_row("a"), _row("b"))
    problems = ho.check_decisions(key, {"001": _decision("iyi")}, ["001", "002"])
    assert "002: karar yok" in problems and "001: gecersiz sonuc 'iyi'" in problems


@pytest.mark.parametrize("first,second,expected", [
    ("dogru", None, "dogru"), ("bulunamadi", None, "bulunamadi"),
    ("yanlis", "yanlis", "yanlis"), ("eksik", "eksik", "eksik"),
    ("eksik", "dogru", "uyusmaz"), ("yanlis", "eksik", "uyusmaz"),
])
def test_final_result(first, second, expected):
    assert ho.final_result(_decision(first), _decision(second) if second else None) == expected


def test_second_reading_is_required():
    with pytest.raises(ValueError):
        ho.final_result(_decision("yanlis"), None)


def test_summary_counts_missing_parts_separately():
    key = _key(*[_row(c) for c in "abcd"])
    first = dict(zip(key["rows"], map(_decision, ("dogru", "eksik", "yanlis", "eksik"))))
    second = {"002": _decision("eksik"), "003": _decision("yanlis"), "004": _decision("dogru")}
    summary = ho.summarize(key, first, second)["summary"]
    assert (summary["hatasiz"], summary["tam_dogru"]) == (3, 1)
    assert (summary["eksik"], summary["yanlis"], summary["uyusmaz"]) == (1, 1, 1)


def test_one_wrong_reading_is_enough_to_fail():
    key = _key(_row("a"))
    summary = ho.summarize(key, {"001": _decision("yanlis")}, {"001": _decision("eksik")})["summary"]
    assert (summary["hatasiz"], summary["uyusmaz"]) == (0, 1)


def test_command_line_round_trip_and_scores_only(tmp_path, capsys):
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps({"report_name": "heldout", "rows": [_row("h01"), _row("h02")]}), encoding="utf-8")
    key = str(tmp_path / "anahtar.json")
    assert ho.main(["hazirla", str(answers), "--paket", str(tmp_path / "p1"), "--anahtar", key]) == 0
    (tmp_path / "o1").mkdir()
    (tmp_path / "o2").mkdir()
    (tmp_path / "o1" / "a.json").write_text(json.dumps({"001": _decision("dogru"), "002": _decision("yanlis")}), encoding="utf-8")
    assert ho.main(["ikinci", "--anahtar", key, "--okuma", str(tmp_path / "o1"), "--paket", str(tmp_path / "p2")]) == 0
    assert (tmp_path / "p2" / "paket_01.txt").read_text(encoding="utf-8").count("########") == 1
    report = tmp_path / "rapor.json"
    base = ["ozet", "--anahtar", key, "--okuma", str(tmp_path / "o1"), "--rapor", str(report), "--yalniz-puan"]
    assert ho.main(base) == 1  # ikinci okuma eksik
    (tmp_path / "o2" / "a.json").write_text(json.dumps({"002": _decision("yanlis")}), encoding="utf-8")
    assert ho.main(base + ["--ikinci", str(tmp_path / "o2")]) == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["summary"]["yanlis"] == 1 and "rows" not in data
    assert "h02" not in report.read_text(encoding="utf-8")
