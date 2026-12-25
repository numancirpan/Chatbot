"""tests/k1_compare.py: main ile PR'in Katman 1 farkini dogru yaziyor mu (modelsiz)."""

from tests.k1_compare import _scope_result, compare


def _result(query, missed_queries, missed_variants=()):
    return {
        "query": query,
        "variant": 0.5,
        "counts": {"query": 10, "variant": 20},
        "missed_queries": list(missed_queries),
        "missed_variants": list(missed_variants),
    }


def test_compare_lists_gained_and_lost_questions():
    base = {"genel": _result(0.8, ["a", "b"]), "bolum": _result(0.7, ["a", "b", "c"], ["x | v1"])}
    head = {"genel": _result(0.8, ["a", "d"]), "bolum": _result(0.8, ["a", "b"], ["x | v1", "y | v2"])}
    text = compare(base, head)
    assert "PR'la bulunan ana sorular: b. PR'la kacan ana sorular: d." in text
    assert "PR'la bulunan ana sorular: c. PR'la kacan ana sorular: yok. Varyantlar: 0 kazanildi, 1 kaybedildi." in text
    assert "| Bilgisayar Muhendisligi secili | 70.0% | 80.0% |" in text


def test_compare_reports_repeat_check():
    run = {"genel": _result(0.8, ["a"]), "bolum": _result(0.7, ["a"])}
    other = {"genel": _result(0.7, ["a", "b"]), "bolum": _result(0.7, ["a"])}
    assert "birebir ayni" in compare(run, run, repeat=dict(run))
    assert "FARKLI" in compare(run, run, repeat=other)


def test_scope_result_keeps_only_query_misses_as_ids():
    misses = [("q1", "query", "soru", []), ("q1", "variant", "varyant", []), ("q2", "variant", "v2", [])]
    result = _scope_result({"query": 0.9, "variant": 0.8}, misses, {"query": 10, "variant": 20})
    assert result["missed_queries"] == ["q1"]
    assert result["missed_variants"] == ["q1 | varyant", "q2 | v2"]
