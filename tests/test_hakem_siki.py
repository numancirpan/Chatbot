"""Siki hakem istemi, ozeti ve 27 Aralik okumalariyla kiyas (modelsiz, agsiz)."""
import json
from pathlib import Path

from tests import hakem_siki as hs

ROW = {
    "id": "x1", "question": "Kaç gün?", "turns": ["Kaç gün?"], "behavior": "answer",
    "behavior_text": "Kanıta dayanır.", "answer": "25 iş günü.", "evidence": "[Kaynak 1] Yönerge\nSüre 25 iş günüdür {madde}.",
}


def _reply(sonuc="dogru", uyuyor=True, alinti="Süre 25 iş günüdür"):
    claims = [{"iddia": "25 gün", "kaynak": 1, "kimin_icin": "herkes", "uyuyor": uyuyor}]
    return json.dumps({"iddialar": claims, "eksik_oge": "", "alinti": alinti, "neden": "x", "sonuc": sonuc})


def test_prompt_has_the_asker_and_expected_answer_only_when_given():
    text = hs.build_prompt(ROW, "makine_muhendisligi", "Önce 25 gün.")
    assert "Makine Mühendisliği" in text and "Önce 25 gün." in text and "{madde}" in text
    assert "BEKLENEN CEVAP" not in hs.build_prompt(ROW, "makine_muhendisligi")


def test_verdict_comes_after_the_claims():
    # think kapali calisiyor: model once iddialari yazmali, karar en sonda gelmeli
    assert list(hs.SCHEMA["properties"])[0] == "iddialar" and list(hs.SCHEMA["properties"])[-1] == "sonuc"


def test_bad_replies_become_errors_not_verdicts():
    assert "judge_error" in hs.judge(lambda *_: "{bozuk", ROW, "")
    assert "judge_error" in hs.judge(lambda *_: _reply("belki"), ROW, "")
    assert hs.summarize([hs.judge(lambda *_: "{bozuk", ROW, "")])["hatasiz"] == 0


def test_summary_marks_missing_quotes_and_contradictions():
    rows = [hs.judge(lambda *_: r, ROW, "") for r in (_reply(), _reply(uyuyor=False), _reply("yanlis", alinti="uydurma"))]
    summary = hs.summarize(rows)
    assert (summary["hatasiz"], summary["yanlis"]) == (2, 1)
    assert (summary["alinti_kanitta_yok"], summary["uymayan_iddiali_dogru"]) == (1, 1)


def test_compare_ignores_changed_answers():
    row = hs.judge(lambda *_: _reply("yanlis"), ROW, "")
    reference = [{"id": "x1", "cevap_ozeti": hs.answer_hash(ROW["answer"]), "sonuc": "yanlis"}]
    result = hs.compare([row], reference, {"x1": True})
    assert (result["bilinen_yanlisi_yakaladi"], result["eski_hakem_yakaladi"]) == (1, 0)
    assert hs.compare([dict(row, cevap_ozeti="baska")], reference) is None


def test_an_unfitting_claim_makes_the_answer_suspect_whatever_the_verdict():
    rows = [hs.judge(lambda *_: r, ROW, "") for r in (_reply(), _reply("eksik", uyuyor=False), _reply("yanlis"))]
    assert [hs.is_suspect(row) for row in rows] == [False, True, True]
    summary = hs.summarize(rows)
    assert summary["supheli"] == 2 and not any(isinstance(value, list) for value in summary.values())  # 3. katman: yalniz sayi
    reference = [{"id": "x1", "cevap_ozeti": hs.answer_hash(ROW["answer"]), "sonuc": "yanlis"}]
    result = hs.compare([rows[1]], reference)
    assert (result["bilinen_yanlisi_yakaladi"], result["bilinen_yanlisi_isaretledi"]) == (0, 1)


def test_reference_has_no_layer_three():
    data = json.loads((Path(__file__).resolve().parents[1] / "data" / "hakem_kiyas.json").read_text(encoding="utf-8"))
    assert {item["set"] for item in data["kararlar"]} == {"answer", "pilot_makine"} and len(data["kararlar"]) == 114
