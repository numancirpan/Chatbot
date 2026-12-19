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
from functools import lru_cache
from typing import Any, Dict, List, Optional

import requests

from core import settings


class LLMError(RuntimeError):
    """LLM'e ulasilamadi, zaman asimi oldu ya da cevap beklenen bicimde degil."""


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

    def generate_json(self, model, prompt, schema, *, options=None, timeout=None, chat=False) -> str:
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
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
                timeout=timeout or settings.LLM_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"LLM servisi istegi basarisiz ({self.base_url}): {exc}") from exc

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
