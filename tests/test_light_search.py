"""Hafif arama (core/light_search.py): kucuk bir sahte ONNX modeli ve sozlukle dener.

Gercek e5 modeli burada indirilmez; GitHub Actions'taki K1 adimi gercek modelle olcer.
"""

import json

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
tokenizers = pytest.importorskip("tokenizers")

from core import light_search  # noqa: E402

VOCAB = {"<pad>": 0, "[UNK]": 1, "query:": 2, "passage:": 3, "staj": 4, "yaz": 5, "okulu": 6, "sınav": 7}
DIM = 4


@pytest.fixture()
def model_dir(tmp_path):
    from onnx import TensorProto, helper, numpy_helper
    from tokenizers import Tokenizer, models, pre_tokenizers

    rng = np.random.default_rng(0)
    table = rng.normal(size=(len(VOCAB), DIM)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("Gather", ["table", "input_ids"], ["last_hidden_state"], axis=0)],
        "tiny-e5",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "t"]),
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["b", "t"]),
        ],
        [helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, ["b", "t", DIM])],
        initializer=[numpy_helper.from_array(table, "table")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, tmp_path / "model.onnx")

    tokenizer = Tokenizer(models.WordLevel(VOCAB, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    return tmp_path, table


def _expected(table, words):
    vec = table[[VOCAB[w] for w in words]].mean(axis=0)
    return vec / np.linalg.norm(vec)


def test_ortalama_havuzlama_ve_normalize(model_dir):
    path, table = model_dir
    encoder = light_search.OnnxE5Encoder(str(path))
    got = encoder.encode(["staj", "yaz okulu sınav"], prefix="passage: ")
    # Kisa metin dolgu (pad) aldi; dolgu ortalamaya katilmamali
    assert np.allclose(got[0], _expected(table, ["passage:", "staj"]), atol=1e-5)
    assert np.allclose(got[1], _expected(table, ["passage:", "yaz", "okulu", "sınav"]), atol=1e-5)
    assert np.allclose(np.linalg.norm(got, axis=1), 1.0, atol=1e-5)


def test_sorgu_oneki(model_dir):
    path, table = model_dir
    encoder = light_search.OnnxE5Encoder(str(path))
    assert np.allclose(encoder.encode_query("staj"), _expected(table, ["query:", "staj"]), atol=1e-5)


def test_numpy_arama_en_yakini_once_verir(model_dir, tmp_path_factory):
    path, _ = model_dir
    encoder = light_search.OnnxE5Encoder(str(path))
    texts = ["staj", "yaz okulu", "sınav"]
    vector_dir = tmp_path_factory.mktemp("vectors")
    np.save(vector_dir / light_search.VECTORS_FILE, encoder.encode(texts, prefix="passage: "))
    (vector_dir / light_search.IDS_FILE).write_text(json.dumps(["c-staj", "c-yaz", "c-sinav"]))

    store = light_search.NumpyVectorStore(encoder=encoder, vector_dir=str(vector_dir))
    assert len(store) == 3
    docs = store.similarity_search("yaz okulu", k=2)
    assert docs[0].metadata["chunk_id"] == "c-yaz"
    assert len(docs) == 2 and docs[0].score >= docs[1].score
    assert len(store.similarity_search("staj", k=10)) == 3  # k parca sayisindan buyukse hepsi


def test_dosya_kontrolu_ve_sayim(model_dir, tmp_path_factory):
    path, _ = model_dir
    vector_dir = tmp_path_factory.mktemp("bos")
    assert not light_search.light_files_exist(str(path), str(vector_dir))
    np.save(vector_dir / light_search.VECTORS_FILE, np.zeros((2, DIM), dtype=np.float32))
    (vector_dir / light_search.IDS_FILE).write_text(json.dumps(["a", "b"]))
    assert light_search.light_files_exist(str(path), str(vector_dir))
    assert light_search.read_vector_count(str(vector_dir)) == 2


def test_arka_uc_secimi(monkeypatch):
    from core import chatbot, settings

    monkeypatch.setattr(settings, "VECTOR_BACKEND", "chroma")
    assert chatbot.choose_vector_backend() == "chroma"
    monkeypatch.setattr(settings, "VECTOR_BACKEND", "auto")
    monkeypatch.setattr(chatbot, "light_files_exist", lambda: True)
    assert chatbot.choose_vector_backend() == "light"
    monkeypatch.setattr(chatbot, "light_files_exist", lambda: False)
    assert chatbot.choose_vector_backend() == "chroma"


def test_ort_bicimi_ayni_sonucu_verir(model_dir):
    from pipeline.build_vectors import convert_to_ort_format

    path, _ = model_dir
    (path / "model.onnx").rename(path / "model_int8.onnx")
    convert_to_ort_format(str(path / "model_int8.onnx"))
    assert (path / "model_int8.ort").exists()
    from_ort = light_search.OnnxE5Encoder(str(path), model_format="auto")
    from_onnx = light_search.OnnxE5Encoder(str(path), model_format="onnx")
    assert from_ort.model_path.endswith(".ort") and from_onnx.model_path.endswith(".onnx")
    texts = ["staj", "yaz okulu sınav"]
    assert np.allclose(from_ort.encode(texts, "passage: "), from_onnx.encode(texts, "passage: "), atol=1e-5)


def test_kelime_tablosu_ayrilinca_sonuc_ayni(tmp_path):
    """Buyuk kelime tablosu modelden ayrilip mmap'li numpy dosyasina tasininca vektorler degismemeli."""
    from onnx import TensorProto, helper, numpy_helper
    from tokenizers import Tokenizer, models, pre_tokenizers

    from pipeline.build_vectors import split_word_embeddings

    rows = 10001  # gercek tablo 250 bin satir; ayirma 10 bin ve ustu tablolara uygulanir
    rng = np.random.default_rng(1)
    table = rng.normal(size=(rows, DIM)).astype(np.float32)
    bias = rng.normal(size=(DIM,)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["table", "input_ids"], ["words"], axis=0),
            helper.make_node("Add", ["words", "bias"], ["last_hidden_state"]),
        ],
        "tiny-e5",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "t"]),
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["b", "t"]),
        ],
        [helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, ["b", "t", DIM])],
        initializer=[numpy_helper.from_array(table, "table"), numpy_helper.from_array(bias, "bias")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    full, cut = tmp_path / "full", tmp_path / "cut"
    full.mkdir(), cut.mkdir()
    onnx.save(model, full / "model.onnx")
    tokenizer = Tokenizer(models.WordLevel(VOCAB, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    for folder in (full, cut):
        tokenizer.save(str(folder / "tokenizer.json"))

    assert split_word_embeddings(str(full / "model.onnx"), str(cut / "model.onnx"), str(cut / light_search.WORD_TABLE_FILE))
    assert np.load(cut / light_search.WORD_TABLE_FILE).dtype == np.float16

    texts = ["staj", "yaz okulu sınav"]
    original = light_search.OnnxE5Encoder(str(full)).encode(texts, "passage: ")
    split = light_search.OnnxE5Encoder(str(cut))
    assert split.word_table is not None and "input_ids" not in split.input_names
    # float16 tablo yuzunden kucuk fark olur
    assert np.allclose(split.encode(texts, "passage: "), original, atol=2e-3)


def test_bm25_kok_on_ek():
    from core.retrieval import search_tokens

    assert search_tokens("Akademik Takvimi", prefix=5) == search_tokens("akademik takvim", prefix=5) == ["akade", "takvi"]
    assert search_tokens("2026-2027 takvimde", prefix=5) == ["2026", "2027", "takvi"]
    assert search_tokens("staj gün", prefix=5) == ["staj", "gun"]
    assert search_tokens("Takvimi", prefix=0) == ["takvimi"]
