"""core/settings.py: .env okuma ve oncelik sirasi."""

import importlib

from core import settings


def test_env_file_parsing(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# yorum satiri\nT_PLAIN=1\nT_QUOTED="tirnakli deger"\n\nbozuk satir\nT_FROM_ENV=dosyadan\n',
        encoding="utf-8",
    )
    for key in ("T_PLAIN", "T_QUOTED"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("T_FROM_ENV", "ortamdan")

    loaded = settings.load_env_file(env_file)

    assert loaded == {"T_PLAIN": "1", "T_QUOTED": "tirnakli deger"}
    # Ortam degiskeni .env'deki degerin onune gecer.
    assert settings.os.environ["T_FROM_ENV"] == "ortamdan"
    for key in loaded:
        monkeypatch.delenv(key, raising=False)


def test_missing_env_file_is_fine(tmp_path):
    assert settings.load_env_file(tmp_path / "yok.env") == {}


def test_environment_overrides_and_bad_numbers(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://10.0.0.5:11434/")
    monkeypatch.setenv("CHATBOT_ENABLE_RERANKER", "0")
    monkeypatch.setenv("CHATBOT_ANSWER_NUM_CTX", "sayi-degil")
    monkeypatch.setenv("CHATBOT_CORS_ORIGINS", "http://a.test, http://b.test")
    try:
        reloaded = importlib.reload(settings)
        assert reloaded.OLLAMA_BASE_URL == "http://10.0.0.5:11434"
        assert reloaded.ENABLE_RERANKER is False
        assert reloaded.ANSWER_NUM_CTX == 16384  # bozuk deger yerine varsayilan (20 parcalik istem icin buyutuldu)
        assert reloaded.CORS_ORIGINS == ["http://a.test", "http://b.test"]
    finally:
        monkeypatch.undo()
        importlib.reload(settings)
