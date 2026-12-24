"""Dil modeli (LLM) katmani.

Chatbot ve hakem LLM'e dogrudan HTTP istegi atmaz; buradaki saglayicilardan birini kullanir.
Hangisinin kullanilacagi `LLM_PROVIDER` ayariyla secilir (`.env` ya da ortam degiskeni):

- `ollama` (varsayilan): yerel Ollama sunucusu. Tez olcumleri bununla yapildi.
- `openai`: OpenAI uyumlu herhangi bir servis (`/chat/completions`). Bilgisayar kapaliyken
  bulutta gercek LLM ile olcum icin. `LLM_API_BASE_URL` ve `LLM_API_KEY` gerekir.
- `stub`: ag kullanmayan sahte model. Testlerde ve LLM'siz gelistirmede kullanilir.

Her saglayici iki sey yapar: bir istemi gonderip JSON metni dondurmek (`generate_json`) ve
kurulu modelleri listelemek (`list_models`). Hata olursa `LLMError` firlatir; boylece
cagiran kod (or. API) LLM kapaliyken 500 vermek yerine kontrollu bir cevap donebilir.
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from typing import Any, Dict, Iterator, List, Optional

import requests

from core import settings


class LLMError(RuntimeError):
    """LLM'e ulasilamadi, zaman asimi oldu ya da cevap beklenen bicimde degil.

    quota: neden kota ya da hiz siniriysa (HTTP 429) True; arayuz bunu kesintiden ayirir.
    """

    def __init__(self, message: str = "", *, quota: bool = False):
        super().__init__(message)
        self.quota = quota


class LLMProvider:
    name = "base"

    def generate_json(
        self,
        model: str,
        prompt: str,
        schema: Dict[str, Any],
        *,
        options: Optional[Dict[str, Any]] = None,
        timeout: Optional[int] = None,
        chat: bool = False,
    ) -> str:
        """Istemi gonderir, `schema`'ya uyan JSON metnini dondurur.

        `options`: temperature, num_ctx, stop, repeat_penalty gibi uretim ayarlari.
        `chat=True`: istem tek bir kullanici mesaji olarak sohbet ucuna gider (hakem boyle calisir).
        """
        raise NotImplementedError

    def stream_json(
        self,
        model: str,
        prompt: str,
        schema: Dict[str, Any],
        *,
        options: Optional[Dict[str, Any]] = None,
        timeout: Optional[int] = None,
    ) -> Iterator[str]:
        """Ayni istegi parca parca dondurur; parcalar birlestirilince generate_json'in metni olur.

        Akis desteklemeyen saglayicilar butun metni tek parca olarak verir.
        """
        yield self.generate_json(model, prompt, schema, options=options, timeout=timeout)

    def list_models(self) -> List[str]:
        return []

    def is_available(self) -> bool:
        return True

    def unload(self, model: str) -> None:
        """Modeli bellekten bosaltir (yalnizca yerel saglayicida anlamli)."""
        return None


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def _post(self, path: str, payload: Dict[str, Any], timeout: int) -> Dict[str, Any]:
        try:
            response = requests.post(f"{self.base_url}{path}", json=payload, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            raise LLMError(f"Ollama istegi basarisiz ({self.base_url}{path}): {exc}") from exc

    def generate_json(self, model, prompt, schema, *, options=None, timeout=None, chat=False) -> str:
        timeout = timeout or settings.LLM_TIMEOUT_SECONDS
        common = {"model": model, "format": schema, "stream": False, "think": False, "options": options or {}}
        if chat:
            data = self._post("/api/chat", {**common, "messages": [{"role": "user", "content": prompt}]}, timeout)
            text = (data.get("message") or {}).get("content")
        else:
            data = self._post("/api/generate", {**common, "prompt": prompt}, timeout)
            text = data.get("response")
        if not isinstance(text, str):
            raise LLMError("Ollama cevabinda metin yok")
        return text

    def stream_json(self, model, prompt, schema, *, options=None, timeout=None):
        payload = {
            "model": model,
            "prompt": prompt,
            "format": schema,
            "stream": True,
            "think": False,
            "options": options or {},
        }
        try:
            with requests.post(
                f"{self.base_url}/api/generate", json=payload, stream=True, timeout=timeout or settings.LLM_TIMEOUT_SECONDS
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise LLMError(f"Ollama hatasi: {data['error']}")
                    if data.get("response"):
                        yield data["response"]
                    if data.get("done"):
                        break
        except (requests.RequestException, ValueError) as exc:
            raise LLMError(f"Ollama akis istegi basarisiz ({self.base_url}): {exc}") from exc

    def list_models(self) -> List[str]:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
            return [item.get("name", "") for item in response.json().get("models", [])]
        except (requests.RequestException, ValueError):
            return []

    def is_available(self) -> bool:
        try:
            requests.get(self.base_url, timeout=0.5)
            return True
        except requests.RequestException:
            return False

    def unload(self, model: str) -> None:
        try:
            requests.post(f"{self.base_url}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
        except requests.RequestException:
            pass


def strip_code_fence(text: str) -> str:
    """Bazi servisler JSON'u ```json ... ``` icine koyabiliyor; cevabin kendisini birakir."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        if stripped.rstrip().endswith("```"):
            stripped = stripped.rstrip()[:-3]
    return stripped.strip()


class OpenAICompatibleProvider(LLMProvider):
    """OpenAI'nin `/chat/completions` bicimini konusan herhangi bir servis."""

    name = "openai"

    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    # Gecici sayilan durumlar: kota/hiz siniri (429) ve sunucu tarafi hatalar. Gemini'nin
    # ucretsiz katmani dakikalik siniri asinca 429 dondurur; kisa bir bekleme cogu zaman yeter.
    RETRY_STATUSES = {429, 500, 502, 503, 504}
    MAX_WAIT_SECONDS = 30

    def _wait_seconds(self, attempt: int, response: Any = None) -> float:
        """Servis Retry-After basligi verdiyse ona uyar; yoksa 2, 4, 8... saniye bekler."""
        retry_after = None
        if response is not None:
            retry_after = (getattr(response, "headers", None) or {}).get("Retry-After")
        try:
            wait = float(retry_after) if retry_after is not None else settings.LLM_RETRY_BASE_SECONDS * (2**attempt)
        except ValueError:
            wait = settings.LLM_RETRY_BASE_SECONDS * (2**attempt)
        return max(0.0, min(wait, self.MAX_WAIT_SECONDS))

    @staticmethod
    def _payload(model, prompt, schema, options) -> Dict[str, Any]:
        options = options or {}
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": options.get("temperature", 0),
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "cevap", "schema": schema},
            },
        }
        if options.get("stop"):
            payload["stop"] = options["stop"]
        return payload

    def generate_json(self, model, prompt, schema, *, options=None, timeout=None, chat=False) -> str:
        payload = self._payload(model, prompt, schema, options)
        url = f"{self.base_url}/chat/completions"
        attempts = max(0, settings.LLM_MAX_RETRIES) + 1
        last_error = "bilinmeyen hata"
        quota = False
        for attempt in range(attempts):
            response = None
            try:
                response = requests.post(
                    url,
                    json=payload,
                    headers=self._headers(),
                    timeout=timeout or settings.LLM_TIMEOUT_SECONDS,
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_error = f"baglanti/zaman asimi: {exc}"
                quota = False
            else:
                status = getattr(response, "status_code", 200)
                quota = status == 429
                if status in self.RETRY_STATUSES:
                    last_error = "kota ya da hiz siniri doldu (HTTP 429)" if status == 429 else f"sunucu hatasi (HTTP {status})"
                else:
                    try:
                        response.raise_for_status()
                        content = response.json()["choices"][0]["message"]["content"]
                    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
                        raise LLMError(f"LLM servisi istegi basarisiz ({self.base_url}): {exc}") from exc
                    if not isinstance(content, str):
                        raise LLMError(f"LLM servisi cevabinda metin yok ({self.base_url})")
                    return strip_code_fence(content)
            if attempt < attempts - 1:
                time.sleep(self._wait_seconds(attempt, response))
        raise LLMError(f"LLM servisi istegi basarisiz ({self.base_url}), {attempts} deneme: {last_error}", quota=quota)

    def stream_json(self, model, prompt, schema, *, options=None, timeout=None) -> Iterator[str]:
        """Cevabi yazildikca verir (Server-Sent Events: "data: {...}" satirlari, sonda "data: [DONE]").

        Yeniden deneme yalniz ilk parcadan ONCE yapilir: ekrana yazi gittikten sonra bastan baslamak
        ayni cumleyi iki kez gosterirdi. Akis yarida koparsa LLMError; cagiran kod kesinti cevabini verir.
        Servis akisli istegi tanimazsa (HTTP 400) ya da duz JSON dondururse cevap tek parca alinir.
        """
        payload = {**self._payload(model, prompt, schema, options), "stream": True}
        # Sikistirilmis akista parcalar tamponda bekleyebilir; duz metin istenir.
        headers = {**self._headers(), "Accept-Encoding": "identity"}
        attempts = max(0, settings.LLM_MAX_RETRIES) + 1
        last_error = "bilinmeyen hata"
        quota = False
        for attempt in range(attempts):
            response = None
            started = False
            try:
                with requests.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=timeout or settings.LLM_TIMEOUT_SECONDS,
                    stream=True,
                ) as response:
                    status = response.status_code
                    quota = status == 429
                    if status in self.RETRY_STATUSES:
                        last_error = "kota ya da hiz siniri doldu (HTTP 429)" if quota else f"sunucu hatasi (HTTP {status})"
                    elif status == 400:
                        break
                    else:
                        response.raise_for_status()
                        for piece in self._stream_pieces(response):
                            started = True
                            yield piece
                        if not started:
                            raise LLMError(f"LLM servisi akisinda metin yok ({self.base_url})")
                        return
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as exc:
                if started:
                    raise LLMError(f"LLM servisi akisi yarida kesildi ({self.base_url}): {exc}") from exc
                last_error = f"baglanti/zaman asimi: {exc}"
                quota = False
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                raise LLMError(f"LLM servisi akis istegi basarisiz ({self.base_url}): {exc}") from exc
            if attempt < attempts - 1:
                time.sleep(self._wait_seconds(attempt, response))
        else:
            raise LLMError(f"LLM servisi istegi basarisiz ({self.base_url}), {attempts} deneme: {last_error}", quota=quota)
        yield self.generate_json(model, prompt, schema, options=options, timeout=timeout)

    def _stream_pieces(self, response) -> Iterator[str]:
        if response.headers.get("Content-Type", "").startswith("application/json"):
            yield response.json()["choices"][0]["message"]["content"]
            return
        finished = False
        for line in response.iter_lines():
            if not line.startswith(b"data:"):
                continue
            data = line[len(b"data:"):].strip()
            if data == b"[DONE]":
                return
            event = json.loads(data)
            if isinstance(event, list):  # Gemini hatayi liste icinde gonderebiliyor
                event = event[0]
            if event.get("error"):
                error = event["error"]
                raise LLMError(f"LLM servisi akis hatasi: {error}", quota=isinstance(error, dict) and error.get("code") == 429)
            for choice in event.get("choices") or []:
                piece = (choice.get("delta") or {}).get("content")
                if piece:
                    yield piece
                finished = finished or bool(choice.get("finish_reason"))
        if not finished:
            raise requests.exceptions.ChunkedEncodingError("akis bitis isareti gelmeden kapandi")

    def list_models(self) -> List[str]:
        try:
            response = requests.get(f"{self.base_url}/models", headers=self._headers(), timeout=10)
            response.raise_for_status()
            return [item.get("id", "") for item in response.json().get("data", [])]
        except (requests.RequestException, ValueError):
            return []


STUB_TEXT = "Bu cevap testler icin sahte dil modelinden geldi (LLM_PROVIDER=stub)."


def _stub_value(spec: Dict[str, Any]) -> Any:
    kind = spec.get("type")
    if kind == "array":
        return [_stub_value(spec.get("items", {"type": "string"}))]
    if kind == "boolean":
        return True
    if kind in {"integer", "number"}:
        return 0
    if kind == "object":
        return {key: _stub_value(value) for key, value in spec.get("properties", {}).items()}
    if "enum" in spec:
        return spec["enum"][0]
    return STUB_TEXT


class StubProvider(LLMProvider):
    """Ag kullanmaz; semaya uyan sabit bir JSON uretir. Gelistirme ve testler icin."""

    name = "stub"

    def __init__(self):
        self.calls: List[Dict[str, Any]] = []

    def generate_json(self, model, prompt, schema, *, options=None, timeout=None, chat=False) -> str:
        self.calls.append({"model": model, "prompt": prompt, "options": options or {}, "chat": chat})
        return json.dumps(_stub_value(schema), ensure_ascii=False)

    def list_models(self) -> List[str]:
        return ["stub"]


def create_provider(kind: Optional[str] = None) -> LLMProvider:
    kind = (kind or settings.LLM_PROVIDER).lower()
    if kind == "ollama":
        return OllamaProvider(settings.OLLAMA_BASE_URL)
    if kind in {"openai", "openai_compatible"}:
        if not settings.LLM_API_BASE_URL:
            raise ValueError("LLM_PROVIDER=openai icin LLM_API_BASE_URL ayarlanmali")
        return OpenAICompatibleProvider(settings.LLM_API_BASE_URL, settings.LLM_API_KEY)
    if kind == "stub":
        return StubProvider()
    raise ValueError(f"Bilinmeyen LLM_PROVIDER: {kind!r} (ollama, openai ya da stub olmali)")


@lru_cache(maxsize=1)
def get_provider() -> LLMProvider:
    """Ayarlardaki saglayiciyi bir kez olusturup paylasir."""
    return create_provider()
