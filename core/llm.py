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

import contextlib
import contextvars
import json
import re
import threading
import time
from functools import lru_cache
from typing import Any, Callable, Dict, Iterator, List, Optional

import requests

from core import settings


# Bekleme bildirimi: chatbot akista "yogunluk var, ~N sn" durumunu gostermek icin bunu kurar.
# Saglayici imzalarini degistirmemek icin baglam degiskeni kullanilir (her istek kendi degerini gorur).
_wait_notice: contextvars.ContextVar[Optional[Callable[[float], None]]] = contextvars.ContextVar(
    "llm_wait_notice", default=None
)


@contextlib.contextmanager
def wait_notice(callback: Callable[[float], None]):
    """Bu blok icindeki LLM istekleri beklemeye girerse `callback(saniye)` cagrilir."""
    token = _wait_notice.set(callback)
    try:
        yield
    finally:
        _wait_notice.reset(token)


def _notify_wait(seconds: float) -> None:
    callback = _wait_notice.get()
    if callback and seconds >= 1:
        try:
            callback(seconds)
        except Exception:  # bildirim cevabi bozmamali
            pass


class RateGate:
    """Dakikadaki istek sayisini sinirlar (tek surec icinde, thread'ler arasi).

    Gemini'nin ucretsiz katmani dakikalik siniri asinca 429 dondurur. Istekleri once burada
    siraya sokmak 429'u hic almamayi saglar. Her istek bir yer ayirir; yer yoksa en erken
    bosalacak ana kadar beklenir. Bekleme `max_wait`'i asacaksa None doner (cagiran vazgecer).
    """

    def __init__(self, per_minute: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self.per_minute = max(0, int(per_minute or 0))
        self.window = window
        self.clock = clock
        self._stamps: List[float] = []
        self._lock = threading.Lock()

    def reserve(self, max_wait: float) -> Optional[float]:
        if self.per_minute <= 0:
            return 0.0
        with self._lock:
            now = self.clock()
            self._stamps = [t for t in self._stamps if t > now - self.window]
            if len(self._stamps) < self.per_minute:
                self._stamps.append(now)
                return 0.0
            slot = self._stamps[-self.per_minute] + self.window
            wait = max(0.0, slot - now)
            if wait > max_wait:
                return None
            self._stamps.append(now + wait)
            return wait


_RETRY_DELAY = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')
_QUOTA_ID = re.compile(r'"quotaId"\s*:\s*"([^"]+)"')


def _quota_error_text(kind: str) -> str:
    if kind == "gunluk":
        return "gunluk kota doldu (HTTP 429)"
    if kind == "dakikalik":
        return "dakikalik istek siniri doldu (HTTP 429)"
    return "kota ya da hiz siniri doldu (HTTP 429)"


def quota_kind(body: Any) -> str:
    """HTTP 429 govdesinden hangi kotanin doldugu: "gunluk", "dakikalik" ya da "" (bilinmiyor).

    Gemini govdede "quotaId" verir (or. GenerateRequestsPerDayPerProjectPerModel-FreeTier).
    Gunluk kota dolunca beklemek ise yaramaz: ayni gun icinde yeniden denemek yalniz zaman harcar.
    """
    text = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False, default=str)
    ids = " ".join(_QUOTA_ID.findall(text or ""))
    scope = ids or text or ""
    if "PerDay" in scope:
        return "gunluk"
    if "PerMinute" in scope:
        return "dakikalik"
    return ""


class LLMError(RuntimeError):
    """LLM'e ulasilamadi, zaman asimi oldu ya da cevap beklenen bicimde degil.

    quota: neden kota ya da hiz siniriysa (HTTP 429) True; arayuz bunu kesintiden ayirir.
    transient: hata gecici (servis mesgul, baglanti koptu); ekrana yazi cikmadiysa yeniden denenebilir.
    """

    def __init__(self, message: str = "", *, quota: bool = False, transient: bool = False, quota_kind: str = ""):
        super().__init__(message)
        self.quota = quota
        self.transient = transient
        self.quota_kind = quota_kind  # "gunluk", "dakikalik", "yerel" (bu surecin kendi siniri) ya da ""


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

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    # Gecici sayilan durumlar: kota/hiz siniri (429) ve sunucu tarafi hatalar. Gemini'nin
    # ucretsiz katmani dakikalik siniri asinca 429 dondurur.
    RETRY_STATUSES = {408, 429, 500, 502, 503, 504}
    # Akisin icinde hata olarak gelen gecici durumlar (Gemini: {"error": {"code": 503, "status": "UNAVAILABLE"}}).
    TRANSIENT_ERROR_STATUSES = {"UNAVAILABLE", "RESOURCE_EXHAUSTED", "INTERNAL", "DEADLINE_EXCEEDED"}
    MAX_WAIT_SECONDS = 30
    # Baglanti kurma icin ayri, kisa sure: sunucuya hic ulasilamiyorsa 300 sn beklemek yerine
    # birkac saniyede yeniden denenir. Okuma suresi (cevabin yazilmasi) ayarda kalir.
    CONNECT_TIMEOUT_SECONDS = 10

    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.gate = RateGate(settings.LLM_REQUESTS_PER_MINUTE)

    def _wait_seconds(self, attempt: int, response: Any = None, status: Optional[int] = None) -> float:
        """Siradaki denemeden once ne kadar beklenecegi.

        Retry-After basligi ya da Gemini'nin govdedeki "retryDelay" degeri varsa ona uyulur.
        Yoksa 429'da 10, 20... saniye (dakikalik sinir icin 2-4 sn yetmiyordu, K2 24 Ara),
        sunucu hatasinda 2, 4... saniye. Tek bekleme en fazla 30 sn.
        """
        hint = None
        if response is not None:
            hint = (getattr(response, "headers", None) or {}).get("Retry-After")
            if hint is None and status == 429:
                match = _RETRY_DELAY.search(str(getattr(response, "text", "") or ""))
                hint = match.group(1) if match else None
        base = settings.LLM_QUOTA_WAIT_SECONDS if status == 429 else settings.LLM_RETRY_BASE_SECONDS
        try:
            wait = float(hint) if hint is not None else base * (2**attempt)
        except ValueError:
            wait = base * (2**attempt)
        return max(0.0, min(wait, self.MAX_WAIT_SECONDS))

    @staticmethod
    def _attempts(quota: bool) -> int:
        """Bir istek en fazla kac kez gonderilir: kota (429) ve gecici sunucu hatasinin sayisi ayridir."""
        return max(0, settings.LLM_MAX_RETRIES if quota else settings.LLM_SERVER_RETRIES) + 1

    def _timeout(self, timeout: Optional[int]):
        read = timeout or settings.LLM_TIMEOUT_SECONDS
        return (min(self.CONNECT_TIMEOUT_SECONDS, read), read)

    def _take_slot(self, waited: float) -> float:
        """Dakikalik sinir icin sira bekler; toplam bekleme ust siniri asilacaksa kota hatasi."""
        wait = self.gate.reserve(settings.LLM_MAX_WAIT_SECONDS - waited)
        if wait is None:
            raise LLMError(
                "LLM servisi istegi yapilmadi: dakikalik istek siniri dolu ve bekleme ust siniri asiliyor (HTTP 429 onlemi)",
                quota=True,
                quota_kind="yerel",
            )
        if wait > 0:
            _notify_wait(wait)
            time.sleep(wait)
        return waited + wait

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
        attempts = max(self._attempts(quota=True), self._attempts(quota=False))
        last_error = "bilinmeyen hata"
        quota = False
        kind = ""
        status = None
        waited = 0.0
        for attempt in range(attempts):
            response = None
            status = None
            waited = self._take_slot(waited)
            try:
                response = requests.post(
                    url,
                    json=payload,
                    headers=self._headers(),
                    timeout=self._timeout(timeout),
                )
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as exc:
                last_error = f"baglanti/zaman asimi: {exc}"
                quota = False
            else:
                status = getattr(response, "status_code", 200)
                quota = status == 429
                kind = quota_kind(getattr(response, "text", "")) if quota else ""
                if status in self.RETRY_STATUSES:
                    last_error = _quota_error_text(kind) if status == 429 else f"sunucu hatasi (HTTP {status})"
                    if kind == "gunluk":
                        attempts = attempt + 1  # gunluk kota: ayni gun yeniden denemek bosuna
                        break
                else:
                    try:
                        response.raise_for_status()
                        body = response.json()
                    except ValueError as exc:
                        # 200 ile yarim ya da bozuk govde: baglanti cevap gelirken kopmus; yeniden denenir.
                        last_error = f"bozuk cevap govdesi: {exc}"
                        body = None
                    except requests.RequestException as exc:
                        raise LLMError(f"LLM servisi istegi basarisiz ({self.base_url}): {exc}") from exc
                    if body is not None:
                        try:
                            content = body["choices"][0]["message"]["content"]
                        except (KeyError, IndexError, TypeError) as exc:
                            raise LLMError(f"LLM servisi istegi basarisiz ({self.base_url}): {exc}") from exc
                        if not isinstance(content, str):
                            raise LLMError(f"LLM servisi cevabinda metin yok ({self.base_url})")
                        return strip_code_fence(content)
            if attempt < attempts - 1:
                wait = self._wait_seconds(attempt, response, status)
                if attempt + 1 >= self._attempts(quota) or waited + wait > settings.LLM_MAX_WAIT_SECONDS:
                    # Ogrenciyi bosuna bekletmemek icin: bekleme ust siniri asilacaksa hemen vazgecilir.
                    attempts = attempt + 1
                    break
                _notify_wait(wait)
                time.sleep(wait)
                waited += wait
        raise LLMError(
            f"LLM servisi istegi basarisiz ({self.base_url}), {attempts} deneme: {last_error}",
            quota=quota,
            quota_kind=kind if quota else "",
        )

    def stream_json(self, model, prompt, schema, *, options=None, timeout=None) -> Iterator[str]:
        """Cevabi yazildikca verir (Server-Sent Events: "data: {...}" satirlari, sonda "data: [DONE]").

        Yeniden deneme yalniz ilk parcadan ONCE yapilir: ekrana yazi gittikten sonra bastan baslamak
        ayni cumleyi iki kez gosterirdi. Akis yarida koparsa LLMError (transient): ekrana yazi gidip gitmedigini
        cagiran kod bilir, gitmediyse bastan isteyebilir.
        Servis akisli istegi tanimazsa (HTTP 400) ya da duz JSON dondururse cevap tek parca alinir.
        """
        payload = {**self._payload(model, prompt, schema, options), "stream": True}
        # Sikistirilmis akista parcalar tamponda bekleyebilir; duz metin istenir.
        headers = {**self._headers(), "Accept-Encoding": "identity"}
        # Akista okuma siniri iki veri arasindaki sessizliktir, cevabin toplam suresi degil.
        connect, read = self._timeout(timeout)
        attempts = max(self._attempts(quota=True), self._attempts(quota=False))
        last_error = "bilinmeyen hata"
        quota = False
        kind = ""
        waited = 0.0
        for attempt in range(attempts):
            response = None
            started = False
            status = None
            waited = self._take_slot(waited)
            sent = time.monotonic()
            try:
                with requests.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=(connect, min(read, settings.LLM_STREAM_SILENCE_SECONDS)),
                    stream=True,
                ) as response:
                    status = response.status_code
                    quota = status == 429
                    kind = quota_kind(response.text) if quota else ""
                    if status in self.RETRY_STATUSES:
                        last_error = _quota_error_text(kind) if quota else f"sunucu hatasi (HTTP {status})"
                        if kind == "gunluk":
                            raise LLMError(
                                f"LLM servisi istegi basarisiz ({self.base_url}): {last_error}", quota=True, quota_kind=kind
                            )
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
                    raise LLMError(f"LLM servisi akisi yarida kesildi ({self.base_url}): {exc}", transient=True) from exc
                last_error = f"baglanti/zaman asimi: {exc}"
                quota = False
            except LLMError as exc:
                # Akisin icinde gelen hata (Gemini once 200 verip sonra {"error": ...} gonderebiliyor).
                # Gecici ise ve ekrana henuz bir sey yazilmadiysa yeniden denenir.
                if started or not exc.transient or exc.quota_kind == "gunluk":
                    raise
                last_error = str(exc)
                quota = exc.quota
                kind = exc.quota_kind
            except ValueError as exc:
                # Ilk parcadan once bozuk akis satiri: baglanti yarim veri getirmis; yeniden denenir.
                if started:
                    raise LLMError(f"LLM servisi akisi yarida bozuldu ({self.base_url}): {exc}", transient=True) from exc
                last_error = f"bozuk akis satiri: {exc}"
                quota = False
            except (requests.RequestException, KeyError, IndexError, TypeError, AttributeError) as exc:
                raise LLMError(f"LLM servisi akis istegi basarisiz ({self.base_url}): {exc}") from exc
            waited += time.monotonic() - sent  # sessiz kalan istek de ogrenciyi bekletti
            wait = self._wait_seconds(attempt, response, status)
            if attempt + 1 >= self._attempts(quota) or waited + wait > settings.LLM_MAX_WAIT_SECONDS:
                raise LLMError(
                    f"LLM servisi istegi basarisiz ({self.base_url}), {attempt + 1} deneme: {last_error}",
                    quota=quota,
                    quota_kind=kind if quota else "",
                )
            _notify_wait(wait)
            time.sleep(wait)
            waited += wait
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
                code = error.get("code") if isinstance(error, dict) else None
                state = error.get("status") if isinstance(error, dict) else None
                raise LLMError(
                    f"LLM servisi akis hatasi: {error}",
                    quota=code == 429,
                    transient=code in self.RETRY_STATUSES or state in self.TRANSIENT_ERROR_STATUSES,
                    quota_kind=quota_kind(error) if code == 429 else "",
                )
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
        time.sleep(settings.STUB_SECONDS)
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
