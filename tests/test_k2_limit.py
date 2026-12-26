"""k2-answers'in --limit degeri telefondan "0.0" gelse de calisir (modelsiz, agsiz)."""

import argparse

import pytest

from tests.eval_answers import whole_number


@pytest.mark.parametrize("text,expected", [("0", 0), ("0.0", 0), ("5", 5), ("94.0", 94)])
def test_whole_number_accepts_integer_floats(text, expected):
    assert whole_number(text) == expected


@pytest.mark.parametrize("text", ["2.5", "-1", "abc", ""])
def test_whole_number_rejects_others(text):
    with pytest.raises(argparse.ArgumentTypeError):
        whole_number(text)
