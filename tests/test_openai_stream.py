"""OpenAI uyumlu akis (Gemini): gercek bir yerel HTTP sunucusuna karsi, ag disina cikmadan."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from core import llm
from core.llm import LLMError

ANSWER = json.dumps({"alinti": ["Üst sınır 24 AKTS'dir. [Kaynak 1]"], "cevap": "Üst sınır 24 AKTS'dir. [Kaynak 1]"}, ensure_ascii=False)
PIECES = [ANSWER[i : i + 9] for i in range(0, len(ANSWER), 9)]


def event(piece=None, finish=None):
    choice = {"index": 0, "delta": {"content": piece} if piece else {}, "finish_reason": finish}
    return b"data: " + json.dumps({"choices": [choice]}, ensure_ascii=False).encode() + b"\n\n"


@pytest.fixture
def server(monkeypatch):
    """Siradaki senaryoyu oynatir: (durum kodu, govde parcalari). threading.Event parcasi beklenir."""
    script, requests_seen = [], []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            requests_seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            status, parts, *content_type = script.pop(0)
            self.send_response(status)
            self.send_header("Content-Type", content_type[0] if content_type else "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            for part in parts:
                if isinstance(part, threading.Event):
                    part.wait(5)
                    continue
                self.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(llm.settings, "LLM_MAX_RETRIES", 1)
    monkeypatch.setattr(llm.settings, "LLM_SERVER_RETRIES", 1)
    provider = llm.OpenAICompatibleProvider(f"http://127.0.0.1:{httpd.server_port}/v1", "k")
    yield provider, script, requests_seen
    httpd.shutdown()
    httpd.server_close()


GOOD = [*[event(p) for p in PIECES], event(finish="stop"), b"data: [DONE]\n\n"]


def test_parcalar_akis_bitmeden_gelir(server):
    provider, script, seen = server
    rest = threading.Event()
    script.append((200, [GOOD[0], rest, *GOOD[1:]]))
    stream = provider.stream_json("m", "istem", {"type": "object"})
    assert next(stream) == PIECES[0]  # sunucu kalanini henuz gondermedi
    rest.set()
    assert PIECES[0] + "".join(stream) == ANSWER
    assert seen[0]["stream"] is True and seen[0]["response_format"]["type"] == "json_schema"


def test_ilk_parcadan_once_kota_yeniden_denenir(server):
    provider, script, seen = server
    script.extend([(429, [b"{}"]), (200, GOOD)])
    assert "".join(provider.stream_json("m", "istem", {})) == ANSWER
    assert len(seen) == 2


def test_kota_surerse_neden_kota(server):
    provider, script, _ = server
    script.extend([(429, [b"{}"]), (429, [b"{}"])])
    with pytest.raises(LLMError, match="HTTP 429") as caught:
        list(provider.stream_json("m", "istem", {}))
    assert caught.value.quota is True


def test_yarida_kopan_akis_bastan_baslamaz(server):
    provider, script, seen = server
    script.append((200, GOOD[:3]))
    received = []
    with pytest.raises(LLMError, match="yarida"):
        for piece in provider.stream_json("m", "istem", {}):
            received.append(piece)
    assert received == PIECES[:3] and len(seen) == 1


def test_akis_icinde_gelen_kota_hatasi(server):
    provider, script, seen = server
    quota = (200, [b'data: [{"error": {"code": 429, "message": "quota"}}]\n\n'])
    script.extend([quota, quota])
    with pytest.raises(LLMError) as caught:
        list(provider.stream_json("m", "istem", {}))
    assert caught.value.quota is True
    assert len(seen) == 2  # ilk parcadan once geldigi icin bir kez yeniden denendi


def test_akis_icinde_gelen_gecici_hata_yeniden_denenir(server):
    # Canlida 10 denemenin 2'si "Su anda yanit yazilamiyor" oldu, tekrar sorunca calisti (25 Ara).
    # Gemini 200 verip akisin icinde 503 UNAVAILABLE gonderebiliyor; eskiden bu hemen hataydi.
    provider, script, seen = server
    busy = b'data: [{"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}}]\n\n'
    script.extend([(200, [busy]), (200, GOOD)])
    assert "".join(provider.stream_json("m", "istem", {})) == ANSWER
    assert len(seen) == 2


def test_ilk_parcadan_once_kopan_akis_yeniden_denenir(server):
    provider, script, seen = server
    script.extend([(200, [b'data: {"choices": [{"delta": {"cont']), (200, GOOD)])
    assert "".join(provider.stream_json("m", "istem", {})) == ANSWER
    assert len(seen) == 2


def test_akis_icinde_kalici_hata_yeniden_denenmez(server):
    provider, script, seen = server
    script.append((200, [b'data: [{"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}}]\n\n']))
    with pytest.raises(LLMError):
        list(provider.stream_json("m", "istem", {}))
    assert len(seen) == 1


def test_akis_desteklenmiyorsa_tek_parca(server):
    provider, script, seen = server
    script.extend([(400, [b"{}"]), (200, [json.dumps({"choices": [{"message": {"content": ANSWER}}]}).encode()])])
    assert list(provider.stream_json("m", "istem", {})) == [ANSWER]
    assert "stream" not in seen[1]


def test_servis_akisi_yok_sayarsa_tek_parca(server):
    provider, script, seen = server
    body = json.dumps({"choices": [{"message": {"content": ANSWER}}]}).encode()
    script.append((200, [body], "application/json; charset=utf-8"))
    assert list(provider.stream_json("m", "istem", {})) == [ANSWER]
    assert len(seen) == 1


def test_yetki_hatasi_yeniden_denenmez(server):
    provider, script, seen = server
    script.append((401, [b"{}"]))
    with pytest.raises(LLMError):
        list(provider.stream_json("m", "istem", {}))
    assert len(seen) == 1


def test_sohbet_akisi_ve_son_cevap_ayni(server, no_models, monkeypatch):
    import core.chatbot as chatbot

    provider, script, _ = server
    fenced = [event("```json\n"), *GOOD[:-2], event("\n```", "stop"), GOOD[-1]]
    script.append((200, fenced))
    monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
    events = []
    result = chatbot.RAGChatbot().chat("Yaz okulunda en fazla kaç AKTS alınabilir?", on_event=lambda k, d: events.append((k, d)))
    tokens = [data for kind, data in events if kind == "token"]
    assert len(tokens) > 1 and "".join(tokens) == "Üst sınır 24 AKTS'dir. [Kaynak 1]"
    assert "Üst sınır 24 AKTS'dir." in result["cevap"] and result["kaynaklar"]


BUSY = b'data: [{"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}}]\n\n'
# "alinti" ogrenciye gosterilmez; ekrana ilk yazi "cevap" alaniyla gelir.
QUOTE_ONLY = GOOD[: next(i for i in range(len(PIECES)) if '"cevap"' in "".join(PIECES[: i + 1]))]


def _ask(provider, monkeypatch):
    import core.chatbot as chatbot

    monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
    events = []
    bot = chatbot.RAGChatbot()
    result = bot.chat("Yaz okulunda en fazla kaç AKTS alınabilir?", on_event=lambda k, d: events.append((k, d)))
    return result, "".join(data for kind, data in events if kind == "token")


@pytest.mark.parametrize("broken", [QUOTE_ONLY, [*QUOTE_ONLY, BUSY]], ids=["baglanti-koptu", "servis-mesgul"])
def test_ekrana_yazi_cikmadan_yarida_kesilen_cevap_yeniden_istenir(server, no_models, monkeypatch, broken):
    provider, script, seen = server
    script.extend([(200, broken), (200, GOOD)])
    result, shown = _ask(provider, monkeypatch)
    assert result["durum"] == "yanit" and len(seen) == 2
    assert shown == "Üst sınır 24 AKTS'dir. [Kaynak 1]"


def test_ekrana_yazi_ciktiktan_sonra_kesilen_cevap_yeniden_istenmez(server, no_models, monkeypatch):
    provider, script, seen = server
    script.append((200, GOOD[:-3]))
    result, shown = _ask(provider, monkeypatch)
    assert shown and result["durum"] == "kesinti" and len(seen) == 1


def test_yarida_kesilme_surerse_bir_kez_yeniden_istenir(server, no_models, monkeypatch):
    provider, script, seen = server
    script.extend([(200, QUOTE_ONLY), (200, QUOTE_ONLY)])
    result, shown = _ask(provider, monkeypatch)
    assert not shown and result["durum"] == "kesinti" and len(seen) == 2


def test_sunucu_hatasinda_14_saniyeye_kadar_yeniden_denenir(server, monkeypatch):
    # Canli olcum, 30 Ara: 6 saniyede uc deneme 27 sorunun ikisine yetmedi.
    provider, script, seen = server
    waits = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    monkeypatch.setattr(llm.settings, "LLM_SERVER_RETRIES", 3)  # varsayilan
    script.extend([(503, [b"{}"])] * 3 + [(200, GOOD)])
    assert "".join(provider.stream_json("m", "istem", {})) == ANSWER
    assert waits == [2, 4, 8] and len(seen) == 4


def test_kota_ve_sunucu_hatasinin_deneme_sayisi_ayri(server, monkeypatch):
    provider, script, seen = server
    monkeypatch.setattr(llm.settings, "LLM_SERVER_RETRIES", 3)
    script.extend([(429, [b"{}"])] * 2)  # kota: LLM_MAX_RETRIES=1, yani iki istek
    with pytest.raises(LLMError) as caught:
        list(provider.stream_json("m", "istem", {}))
    assert caught.value.quota is True and len(seen) == 2


def test_sessiz_kalan_istek_erken_birakilip_yeniden_denenir(server, monkeypatch):
    # Canli olcum, 30 Ara: Gemini'den hic veri gelmeyen istek 60 sn'lik zaman asimini bekletti (ilk kelime 66 sn).
    provider, script, seen = server
    monkeypatch.setattr(llm.settings, "LLM_STREAM_SILENCE_SECONDS", 0.3)
    silence = threading.Event()
    script.extend([(200, [silence, *GOOD]), (200, GOOD)])
    started = time.monotonic()
    assert "".join(provider.stream_json("m", "istem", {}, timeout=60)) == ANSWER
    silence.set()
    assert len(seen) == 2 and time.monotonic() - started < 3


def test_sessiz_gecen_sure_de_bekleme_sinirina_sayilir(server, monkeypatch):
    provider, script, seen = server
    monkeypatch.setattr(llm.settings, "LLM_STREAM_SILENCE_SECONDS", 0.3)
    monkeypatch.setattr(llm.settings, "LLM_SERVER_RETRIES", 3)
    monkeypatch.setattr(llm.settings, "LLM_RETRY_BASE_SECONDS", 0.01)
    monkeypatch.setattr(llm.settings, "LLM_MAX_WAIT_SECONDS", 0.5)
    silence = threading.Event()
    script.extend([(200, [silence])] * 4)
    with pytest.raises(LLMError, match="2 deneme") as caught:
        list(provider.stream_json("m", "istem", {}))
    silence.set()
    assert caught.value.quota is False and len(seen) == 2
