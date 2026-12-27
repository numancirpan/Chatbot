"""Canli sorgu vektoru kontrolu (core/vektor_kontrol.py): kucuk sahte modelle."""

import json

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from core import light_search, vektor_kontrol  # noqa: E402
from tests.test_light_search import model_dir  # noqa: E402,F401  (fixture)


def _vectors(encoder, vector_dir):
    texts = ["staj", "yaz okulu", "sınav", "staj yaz", "okulu sınav", "yaz", "staj sınav"]
    np.save(vector_dir / light_search.VECTORS_FILE, encoder.encode(texts, prefix="passage: "))
    (vector_dir / light_search.IDS_FILE).write_text(json.dumps([f"c{i}" for i in range(len(texts))]))


def test_ayni_modelle_kontrol_tam_eslesir(model_dir, tmp_path_factory):  # noqa: F811
    path, _ = model_dir
    encoder = light_search.OnnxE5Encoder(str(path))
    vector_dir = tmp_path_factory.mktemp("vectors")
    _vectors(encoder, vector_dir)
    vektor_kontrol.write_reference(encoder, str(vector_dir))
    result = vektor_kontrol.check(str(path), str(vector_dir), encoder=encoder)
    assert result["n"] == len(vektor_kontrol.QUERIES)
    assert result["min"] == pytest.approx(1.0, abs=1e-5)
    assert result["same_top"] == result["n"]


def test_farkli_vektorlerde_dusuk_benzerlik_gorulur(model_dir, tmp_path_factory):  # noqa: F811
    path, _ = model_dir
    encoder = light_search.OnnxE5Encoder(str(path))
    vector_dir = tmp_path_factory.mktemp("vectors")
    _vectors(encoder, vector_dir)
    rng = np.random.default_rng(1)
    noisy = rng.normal(size=(len(vektor_kontrol.QUERIES), light_search.OnnxE5Encoder(str(path)).encode(["staj"]).shape[1]))
    noisy /= np.linalg.norm(noisy, axis=1, keepdims=True)
    np.save(vector_dir / vektor_kontrol.REFERENCE_FILE, noisy.astype(np.float32))
    assert vektor_kontrol.check(str(path), str(vector_dir), encoder=encoder)["min"] < 0.99


def test_eski_kontrol_dosyasi_reddedilir(model_dir, tmp_path_factory):  # noqa: F811
    path, _ = model_dir
    encoder = light_search.OnnxE5Encoder(str(path))
    vector_dir = tmp_path_factory.mktemp("vectors")
    _vectors(encoder, vector_dir)
    np.save(vector_dir / vektor_kontrol.REFERENCE_FILE, np.zeros((3, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        vektor_kontrol.check(str(path), str(vector_dir), encoder=encoder)


def test_int8_bicimleri():
    from pipeline import build_vectors

    assert set(build_vectors.INT8_MODES) == {"s8", "s8-7bit", "u8"}
    # VNNI'siz islemcide (canli sunucu) tasmayan bicim varsayilan olmali
    assert build_vectors.INT8_MODE == "s8-7bit"
