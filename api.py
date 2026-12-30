from __future__ import annotations

import asyncio
import json
import time
import traceback
from collections import OrderedDict
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from functools import wraps
from threading import Lock, RLock, Thread
from typing import Any, AsyncIterator, Callable, Dict, List, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from core import settings
from core.admin import TOKEN_SECONDS, AdminAuth, TooManyAttempts
from core.chatbot import RAGChatbot
from core.csv_export import csv_lines
from core.doc_urls import current_document_url
from core.duyuru_arama import AnnouncementSearch
from core.duyurular import Announcements
from core.feedback import FeedbackStore
from core.limits import Allowance, LimitExceeded, QuestionLimiter
from core.question_groups import group_similar, summarize
from core.question_log import ERROR, UNANSWERED, QuestionLog, conversation_key
from core.sohbet import is_crisis
from core.sqlite_store import SqliteStore
from core.candidates import CandidateStore, DuplicateCandidate, PersonalDataError


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Depolar acilista acilir: 90 gunu gecen kayitlar soru gelmesini beklemeden silinir."""
    try:
        get_feedback_store()
        get_question_log()
        get_candidate_store()
    except Exception as exc:  # kayit calismasa da sohbet calissin
        print(f"UYARI: kayit deposu acilamadi: {exc}")
    if settings.ANNOUNCEMENTS_URL:
        get_announcements().start()
    Thread(target=_warm_up, name="isinma", daemon=True).start()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Duzce University RAG Chatbot API",
    version="1.1.0",
    description="RAG motorunu HTTP uzerinden sunar; React arayuzu (frontend/) bu API'yi kullanir.",
)

# React gelistirme sunucusu (Vite) varsayilan olarak 5173 portunda calisir; .env ile degistirilebilir.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Agir kaynaklar (chunk'lar, BM25, ChromaDB, modeller) tek bir motorda durur.
# Her sohbet oturumu bu motordan new_session() ile turetilir ve yalnizca kendi
# gecmisini tasir; boylece her yeni sekme modelleri yeniden yuklemez.
#
# Ayni anda gelen sorular: arama butun sohbetlerde sirayla (RAGChatbot.search_lock), dil modelini beklemek
# birlikte yurur. Bir sohbetin kendi mesajlari ise sirayla islenir (bot.turn_lock), cunku ikincisi birincinin
# cevabini gecmiste gorur ve ikisi de ayni oturumun alanlarina yazar.
MAX_SESSIONS = 200
DEFAULT_SESSION_ID = "_default"

_engine_lock = RLock()  # get_engine icinden get_announcements da ister
_engine: RAGChatbot | None = None
_sessions: "OrderedDict[str, RAGChatbot]" = OrderedDict()
_feedback_store: FeedbackStore | None = None
_question_log: QuestionLog | None = None
_candidate_store: CandidateStore | None = None
_admin_auth: AdminAuth | None = None
_question_limiter: QuestionLimiter | None = None
_announcements: Announcements | None = None


AnswerStatus = Literal["yanit", "kaynak_yok", "bolum_gerekli", "kota", "kesinti", "sohbet"]
QuestionStatus = Literal[AnswerStatus, "hata"]
Review = Literal["yeni", "incelendi", "duzeltildi"]
# Ogrencinin begenmeme nedeni; asagidaki Reason ise yoneticinin teshisidir.
UserReason = Literal["", "yanlis", "eksik", "eski"]
Reason = Literal["", "belge_yok", "arama_bulamadi", "model_kacindi", "cevap_yanlis", "kapsam_disi"]


# Uzun metin istemi buyutur ve dakikalik token sinirini yer. Arayuzdeki siniri: web/src/config/limits.ts
MAX_QUESTION_CHARS = 1000


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=MAX_QUESTION_CHARS, description="Ogrencinin sorusu")
    program_scope: str | None = Field(default=None, description="Opsiyonel program/birim kapsami")
    session_id: str | None = Field(default=None, description="Opsiyonel sohbet oturumu kimligi")
    language: Literal["tr", "en"] | None = Field(
        default=None,
        description="Cevap dili (arayuz dili). Verilmezse soru Ingilizceyse Ingilizce, degilse Turkce cevaplanir.",
    )
    deneme: bool = Field(default=False, description="Deneme sorusu: cevaplanir ama soru da cevap da kaydedilmez")


class ResetMemoryRequest(BaseModel):
    session_id: str | None = Field(default=None, description="Opsiyonel sohbet oturumu kimligi")


class Passage(BaseModel):
    kaynak_no: int = Field(..., description="Cevaptaki [Kaynak n] etiketinin numarasi")
    madde: str | None = Field(default=None, description='Madde numarasi ("5"); belge maddelere ayrilmiyorsa bos')
    alinti: str | None = Field(default=None, description="Belgede birebir gecen cumle; dogrulanamadiysa bos")


class SourceItem(BaseModel):
    kategori: str
    baslik: str
    url: str
    guven_skoru: float | None = None
    kaynak_no: int | None = Field(default=None, description="Cevaptaki [Kaynak n] etiketinin numarasi")
    dayanaklar: List[Passage] = Field(default_factory=list, description="Belgenin dayanilan maddeleri ve cumleleri")


class Contact(BaseModel):
    """data/bolum_iletisim.json: hepsi resmi sayfadan okundu; sayfada yazmayan alan bostur."""

    birim: str
    telefon: str | None = None
    dahili: str | None = None
    eposta: str | None = None
    kaynak: str = Field(..., description="Bilginin yazdigi resmi sayfa")
    kontrol: str = Field(..., description="O sayfanin okundugu gun (YYYY-AA-GG)")


class ChatResponse(BaseModel):
    query: str
    cevap: str
    kaynaklar: List[SourceItem]
    durum: AnswerStatus = Field(
        default="yanit", description="Cevabin turu; anlamlari core/chatbot.py last_status aciklamasinda"
    )
    kota_turu: Literal["gunluk", "dakikalik"] | None = Field(
        default=None, description="Yalniz durum 'kota' iken: gunluk kota mi doldu, dakikalik sinir mi"
    )
    oneriler: List[str] = Field(
        default_factory=list, description="Hazir listeden sorular: 'yanit'ta devam sorulari, 'kaynak_yok'ta yakin sorular"
    )
    iletisim: Contact | None = Field(default=None, description="Yalniz durum 'kaynak_yok' iken: basvurulacak birim")


class FeedbackRequest(BaseModel):
    rating: Literal["up", "down"] = Field(..., description="up: begendim, down: begenmedim")
    query: str = Field(..., min_length=1, max_length=2000, description="Cevabi alinan soru")
    answer: str = Field(..., min_length=1, max_length=8000, description="Botun verdigi cevap")
    note: str = Field(default="", max_length=1000, description="Istege bagli kisa not")
    user_reason: UserReason = Field(default="", description="Begenmeme nedeni; begenide yok sayilir")
    sources: List[str] = Field(default_factory=list, max_length=10, description="Cevaptaki kaynak adresleri")
    language: Literal["tr", "en"] = Field(default="tr", description="Arayuz dili")


class AdminLoginRequest(BaseModel):
    password: str = Field(..., min_length=1, max_length=200)


class TrackingRequest(BaseModel):
    """Yalniz gonderilen alan degisir."""

    review: Review | None = None
    admin_note: str | None = Field(default=None, max_length=1000)
    reason: Reason | None = None


class GroupTrackingRequest(BaseModel):
    """Bir gruptaki kayitlarin hepsine ayni neden ya da is durumu verilir."""

    question_ids: List[int] = Field(default_factory=list, max_length=2000)
    feedback_ids: List[int] = Field(default_factory=list, max_length=2000)
    review: Review | None = None
    reason: Reason | None = None


class CandidateRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    expected_answer: str = Field(..., min_length=2, max_length=4000)
    source_url: str = Field(default="", max_length=500, pattern=r"^(https?://\S+)?$", description="Belge yoksa bos")
    program: str = Field(default="", max_length=100)
    language: Literal["tr", "en"] = "tr"
    reason: Reason = ""
    no_personal_data: Literal[True] = Field(..., description="Yonetici kisisel bilgi olmadigini onayladi")


def _normalize_session_id(session_id: str | None) -> str:
    normalized = (session_id or "").strip()
    if not normalized:
        return DEFAULT_SESSION_ID
    if len(normalized) > 128:
        raise HTTPException(status_code=400, detail="session_id en fazla 128 karakter olabilir")
    return normalized


def get_engine() -> RAGChatbot:
    global _engine
    with _engine_lock:
        if _engine is None:
            engine = RAGChatbot()
            if settings.ANNOUNCEMENTS_URL:
                _attach_announcements(engine)
            _engine = engine
        return _engine


def _warm_up() -> None:
    """Aramayi bir kez calistirir: model ve dizin bellege gelsin, bunu yayindan sonra ilk soran ogrenci beklemesin.

    Dil modeli cagrilmaz. Arka planda calisir; o sirada soru gelirse arama kilidinde sirasini bekler.
    """
    try:
        engine = get_engine()
        with _engine_lock:  # get_session ile ayni anda modeli iki kez yuklemesin
            bot = engine.new_session(program_scope="bilgisayar_muhendisligi")
        with bot.search_lock:
            bot.hybrid_search("Zorunlu staj kaç iş günü?")
    except Exception as exc:  # isinma olmasa da ilk soru calisir, yalniz yavas olur
        print(f"UYARI: isinma aramasi yapilamadi: {exc}")


def _attach_announcements(engine: RAGChatbot) -> None:
    """Sabah duyurularini aramaya baglar. Vektorler arka planda hesaplanir; o sirada arama yalniz belgelerle calisir."""
    source = get_announcements()
    store = engine._get_vector_store() if engine.vector_backend == "light" else None
    search = AnnouncementSearch(source, getattr(store, "encoder", None))
    engine.announcement_search = search  # oturumlar motorun kopyasidir, hepsi ayni nesneyi gorur
    source.after_refresh = search.update
    Thread(target=source.notify, name="duyuru-dizini", daemon=True).start()


def get_feedback_store() -> FeedbackStore:
    global _feedback_store
    with _engine_lock:
        if _feedback_store is None:
            _feedback_store = FeedbackStore(settings.FEEDBACK_DB_PATH)
        return _feedback_store


def get_question_log() -> QuestionLog:
    global _question_log
    with _engine_lock:
        if _question_log is None:
            _question_log = QuestionLog(settings.FEEDBACK_DB_PATH)
        return _question_log


def get_candidate_store() -> CandidateStore:
    global _candidate_store
    with _engine_lock:
        if _candidate_store is None:
            _candidate_store = CandidateStore(settings.FEEDBACK_DB_PATH)
        return _candidate_store


def get_announcements() -> Announcements:
    global _announcements
    with _engine_lock:
        if _announcements is None:
            _announcements = Announcements(settings.ANNOUNCEMENTS_URL, settings.ANNOUNCEMENTS_PATH)
        return _announcements


def get_session(session_id: str | None = None, program_scope: str | None = None) -> RAGChatbot:
    key = _normalize_session_id(session_id)
    engine = get_engine()
    with _engine_lock:
        bot = _sessions.get(key)
        if bot is None:
            bot = engine.new_session(program_scope=(program_scope or "").strip())
            _sessions[key] = bot
            # En uzun suredir kullanilmayan oturum atilir; bellek sinirsiz buyumez.
            while len(_sessions) > MAX_SESSIONS:
                _sessions.popitem(last=False)
        else:
            _sessions.move_to_end(key)
        return bot


def _select_program(bot: RAGChatbot, program_scope: str | None) -> None:
    """Arayuzde secili bolum. Oturumun sirasi (turn_lock) alinmisken cagrilir: yazilmakta olan cevabin bolumu degismesin."""
    if program_scope is None:
        return
    bot.program_scope = program_scope.strip()
    if not bot.conversation_state.get("program_scope"):
        bot.conversation_state["program_scope"] = bot.program_scope


@app.get("/health")
def health() -> Dict[str, Any]:
    engine = get_engine()
    return {
        "status": "ok",
        "vector_count": engine.vector_count,
        "chunk_count": len(engine.chunks),
        "session_count": len(_sessions),
    }


@app.get("/announcements")
def announcements(program: str = Query(default="", max_length=60)) -> Dict[str, Any]:
    """Secili bolumun ve fakultesinin duyurulari (sabah taramasi, core/duyurular.py). Dil modeli cagirmaz."""
    return get_announcements().for_program(program)


def _document_urls(bot: RAGChatbot, result: Dict[str, Any]) -> List[str]:
    """Cevabin kaynaklari; cevap bulunamadiysa modelin inceledigi belgeler.

    API "kaynak_yok" cevabinda kaynak listelemez, ama panelde "belge mi yok, model mi kacindi" ayrimi
    icin neye bakildigi gerekir. Selamlamada last_answer_context onceki sorudan kalir, okunmaz.
    """
    if result.get("durum") == "sohbet":
        return []
    cited = [source.get("url", "") for source in result.get("kaynaklar", [])]
    return cited or [current_document_url(item.get("source_url") or "") for item in bot.last_answer_context]


ANSWER_FAILED = "Cevap hazirlanirken bir hata olustu"


class AnswerFailed(Exception):
    """Beklenmeyen hatanin disariya giden hali: ic ayrinti tasimaz."""

    def __init__(self) -> None:
        super().__init__(ANSWER_FAILED)


def _print_failure(exc: Exception) -> None:
    """Hatanin turunu ve kodda nerede ciktigini sunucu gunlugune yazar.

    Hata metni yazilmaz: icinde ogrencinin sorusu gecebilir ve gunluk ne maskelenir ne de 90 gunde silinir.
    """
    steps = [f"{frame.filename.rsplit('/', 1)[-1]}:{frame.lineno} {frame.name}" for frame in traceback.extract_tb(exc.__traceback__)]
    print(f"HATA: soru cevaplanamadi: {type(exc).__name__} ({' > '.join(steps)})")


def _without_details(ask: Callable[..., Dict[str, Any]]) -> Callable[..., Dict[str, Any]]:
    """Cevabi API bicimine getirir; hatanin ayrintisini gunlukte birakir, cagirana AnswerFailed verir."""

    @wraps(ask)
    def wrapped(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        try:
            return ChatResponse(**ask(*args, **kwargs)).model_dump()
        except Exception as exc:
            _print_failure(exc)
            raise AnswerFailed() from None

    return wrapped


@_without_details
def _ask(bot: RAGChatbot, payload: ChatRequest, on_event: Callable[[str, Any], None] | None = None) -> Dict[str, Any]:
    """Soruyu sorar, cevabiyla birlikte kaydeder; /chat ve /chat/stream ayni yoldan gecer.

    Kota ve kesinti metinleri de cevap olarak yazilir. Istisnada ogrenciye cevap gitmedigi icin alan bostur.
    Sureler ogrencinin bekledigi suredir: aramada ve dakikalik model sinirinda sira beklemek de icindedir.
    """
    started = time.monotonic()
    elapsed_ms = lambda: round((time.monotonic() - started) * 1000)
    status, answer, sources, first_token_ms = ERROR, "", [], None

    def notify(kind: str, data: Any) -> None:
        nonlocal first_token_ms
        if kind == "token" and first_token_ms is None:
            first_token_ms = elapsed_ms()
        on_event(kind, data)

    # Kendine zarar vermekten soz eden mesaj hassas saglik bilgisidir; soru kaydina hic yazilmaz.
    log = not payload.deneme and not is_crisis(payload.query)
    with bot.turn_lock:
        _select_program(bot, payload.program_scope)
        try:
            result = bot.chat(payload.query, on_event=notify if on_event else None, language=payload.language)
            if log:
                answer = str(result.get("cevap") or "")
                status, sources = _outcome(bot, result)
            return result
        finally:
            # Sira birakilmadan yazilir: kayit bot.program_scope ve dili okur, sonraki soru onlari degistirebilir.
            if log:
                _log_question(bot, payload, status, answer, sources, elapsed_ms(), first_token_ms)


def _outcome(bot: RAGChatbot, result: Dict[str, Any]) -> tuple[str, List[str]]:
    status = str(result.get("durum") or "yanit")
    try:
        return status, _document_urls(bot, result)
    except Exception as exc:
        print(f"UYARI: sorunun belgeleri okunamadi: {exc}")
        return status, []


def _log_question(
    bot: RAGChatbot,
    payload: ChatRequest,
    status: str,
    answer: str,
    sources: List[str],
    duration_ms: int,
    first_token_ms: int | None,
) -> None:
    """Kayit hatasi sohbeti bozmaz. Uyariya soru ve cevap yazilmaz; sunucu gunlugu maskelenmez."""
    try:
        get_question_log().add(
            query=payload.query,
            status=status,
            answer=answer,
            conversation=conversation_key(payload.session_id),
            program=bot.program_scope or "",
            language=payload.language or bot.answer_language,
            duration_ms=duration_ms,
            first_token_ms=first_token_ms,
            sources=sources,
        )
    except Exception as exc:
        print(f"UYARI: soru kaydedilemedi: {exc}")


def _client_address(request: Request) -> str:
    # Sunucuda istek Caddy'den gelir. Caddy gercek adresi X-Forwarded-For'un SONUNA yazar;
    # bastaki degerleri istemci uydurabilir, o yuzden okunmaz.
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
    return forwarded or (request.client.host if request.client else "")


def get_question_limiter() -> QuestionLimiter:
    global _question_limiter
    with _engine_lock:
        if _question_limiter is None:
            _question_limiter = QuestionLimiter(
                browser=Allowance(settings.BROWSER_QUESTIONS_PER_MINUTE, settings.BROWSER_QUESTIONS_PER_DAY),
                network=Allowance(settings.NETWORK_QUESTIONS_PER_MINUTE, settings.NETWORK_QUESTIONS_PER_DAY),
            )
        return _question_limiter


def limit_questions(payload: ChatRequest, request: Request, x_tarayici: str = Header(default="")) -> None:
    """Soru oturum acilmadan ve akis baslamadan once sayilir; sinirda 429 ve kalan sure doner."""
    if is_crisis(payload.query):
        return  # destek bilgisi hicbir sinira takilmaz; sabit metindir, modele gitmez
    try:
        get_question_limiter().take(browser=x_tarayici.strip()[:64], address=_client_address(request))
    except LimitExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail={"kod": "soru_siniri", "kapsam": exc.scope, "pencere": exc.window, "bekleme_sn": exc.retry_after},
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(limit_questions)])
def chat(payload: ChatRequest) -> ChatResponse:
    try:
        bot = get_session(payload.session_id, payload.program_scope)
        return ChatResponse(**_ask(bot, payload))
    except HTTPException:
        raise
    except AnswerFailed as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from None


@app.post("/reset-memory")
def reset_memory(payload: ResetMemoryRequest | None = None) -> Dict[str, str]:
    bot = get_session(payload.session_id if payload else None)
    with bot.turn_lock:
        bot.clear_memory()
    return {"status": "ok"}


@app.post("/feedback")
def feedback(payload: FeedbackRequest) -> Dict[str, Any]:
    """Bir cevaba begendim/begenmedim ve istege bagli not. IP ya da oturum kimligi saklanmaz."""
    if is_crisis(payload.query):
        return {"status": "ok", "id": None}  # soru kaydinda oldugu gibi: mesaj hicbir yerde saklanmaz
    sources = [url[:500] for url in payload.sources if url.startswith(("http://", "https://"))]
    feedback_id = get_feedback_store().add(
        rating=payload.rating,
        query=payload.query,
        answer=payload.answer,
        note=payload.note,
        user_reason=payload.user_reason,
        sources=sources,
        language=payload.language,
        model=settings.ANSWER_MODEL,
    )
    return {"status": "ok", "id": feedback_id}


def get_admin_auth() -> AdminAuth:
    """Panel kapaliysa (sifre yok) adres hic yokmus gibi 404 doner."""
    global _admin_auth
    with _engine_lock:
        if _admin_auth is None:
            _admin_auth = AdminAuth(settings.ADMIN_PASSWORD)
        auth = _admin_auth
    if not auth.enabled:
        raise HTTPException(status_code=404, detail="Not Found")
    return auth


def require_admin(
    response: Response, authorization: str = Header(default=""), auth: AdminAuth = Depends(get_admin_auth)
) -> str:
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not auth.valid(token.strip()):
        raise HTTPException(status_code=401, detail="Giris gerekli", headers={"WWW-Authenticate": "Bearer"})
    response.headers["Cache-Control"] = "no-store"
    return token.strip()


@app.post("/admin/login")
def admin_login(
    payload: AdminLoginRequest, request: Request, response: Response, auth: AdminAuth = Depends(get_admin_auth)
) -> Dict[str, Any]:
    try:
        token = auth.login(payload.password, _client_address(request))
    except TooManyAttempts as exc:
        raise HTTPException(
            status_code=429, detail="Cok fazla yanlis deneme", headers={"Retry-After": str(exc.retry_after)}
        ) from exc
    if token is None:
        raise HTTPException(status_code=401, detail="Sifre yanlis")
    response.headers["Cache-Control"] = "no-store"
    return {"token": token, "expires_in": TOKEN_SECONDS}


@app.post("/admin/logout")
def admin_logout(token: str = Depends(require_admin), auth: AdminAuth = Depends(get_admin_auth)) -> Dict[str, str]:
    auth.logout(token)
    return {"status": "ok"}


def feedback_filters(
    rating: Literal["up", "down"] | None = None,
    review: Review | None = None,
    user_reason: UserReason | None = Query(default=None, description="Bos metin: neden secilmemis"),
    q: str = Query(default="", max_length=200, description="Soru, cevap ve notlarda gecen kelimeler"),
) -> Dict[str, Any]:
    return {"rating": rating, "review": review, "user_reason": user_reason, "text": q}


def question_filters(
    status: List[QuestionStatus] = Query(default=[], description="Birden cok verilebilir; bossa hepsi"),
    program: str | None = Query(default=None, max_length=100, description="Bos metin: bolum secilmeden sorulanlar"),
    language: Literal["tr", "en"] | None = None,
    since: datetime | None = Query(default=None, description="Bu andan itibaren (dahil)"),
    until: datetime | None = Query(default=None, description="Bu ana kadar (haric)"),
    review: Review | None = None,
    q: str = Query(default="", max_length=200, description="Soruda, cevapta ve yonetici notunda gecen kelimeler"),
    conversation: str | None = Query(default=None, max_length=64, description="Ayni sohbetin sorulari"),
) -> Dict[str, Any]:
    return {
        "statuses": status,
        "program": program,
        "language": language,
        "since": since,
        "until": until,
        "review": review,
        "conversation": conversation,
        "text": q,
    }


def _page(store: SqliteStore, filters: Dict[str, Any], limit: int, before_id: int | None) -> Dict[str, Any]:
    """Yeniden eskiye bir sayfa. next_before_id doluysa sonraki sayfa onunla istenir."""
    rows = store.recent(limit=limit + 1, before_id=before_id, **filters)
    items = rows[:limit]
    return {"items": items, "next_before_id": items[-1]["id"] if len(rows) > limit else None}


def _csv(store: SqliteStore, filters: Dict[str, Any], columns: List[str]) -> StreamingResponse:
    return StreamingResponse(
        csv_lines(store.every(**filters), columns),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{store.TABLE}.csv"', "Cache-Control": "no-store"},
    )


def _track(store: SqliteStore, record_id: int, payload: TrackingRequest) -> Dict[str, Any]:
    item = store.track(record_id, **payload.model_dump())
    if item is None:
        raise HTTPException(status_code=404, detail="Kayit yok ya da suresi doldugu icin silindi")
    return item


@app.get("/admin/feedback", dependencies=[Depends(require_admin)])
def admin_feedback(
    filters: Dict[str, Any] = Depends(feedback_filters),
    limit: int = Query(default=20, ge=1, le=100),
    before_id: int | None = Query(default=None, ge=1),
) -> Dict[str, Any]:
    return _page(get_feedback_store(), filters, limit, before_id)


@app.get("/admin/feedback.csv", dependencies=[Depends(require_admin)])
def admin_feedback_csv(filters: Dict[str, Any] = Depends(feedback_filters)) -> StreamingResponse:
    columns = ["id", "created_at", "rating", "user_reason", "review", "reason", "query", "answer", "note", "admin_note", "sources", "language", "model"]
    return _csv(get_feedback_store(), filters, columns)


@app.patch("/admin/feedback/{record_id}", dependencies=[Depends(require_admin)])
def admin_track_feedback(record_id: int, payload: TrackingRequest) -> Dict[str, Any]:
    return _track(get_feedback_store(), record_id, payload)


@app.get("/admin/questions", dependencies=[Depends(require_admin)])
def admin_questions(
    filters: Dict[str, Any] = Depends(question_filters),
    limit: int = Query(default=20, ge=1, le=100),
    before_id: int | None = Query(default=None, ge=1),
) -> Dict[str, Any]:
    return _page(get_question_log(), filters, limit, before_id)


@app.get("/admin/questions.csv", dependencies=[Depends(require_admin)])
def admin_questions_csv(filters: Dict[str, Any] = Depends(question_filters)) -> StreamingResponse:
    columns = ["id", "created_at", "status", "review", "reason", "conversation", "query", "answer", "admin_note", "program", "language", "first_token_ms", "duration_ms", "sources"]
    return _csv(get_question_log(), filters, columns)


@app.patch("/admin/questions/{record_id}", dependencies=[Depends(require_admin)])
def admin_track_question(record_id: int, payload: TrackingRequest) -> Dict[str, Any]:
    return _track(get_question_log(), record_id, payload)


MAX_GROUPED = 2000  # her tablodan en yeni kayitlar; 1 GB'lik sunucuda gruplama kisa kalsin
MAX_GROUPS = 50


@app.get("/admin/groups", dependencies=[Depends(require_admin)])
def admin_groups() -> Dict[str, Any]:
    """Cevapsiz sorular ve begenilmeyen cevaplar, benzerlerine gore. "Duzeltildi" isaretlenenler girmez;
    ayni soru yeniden gelirse yeni bir kayitla geri doner."""
    questions = get_question_log().recent(MAX_GROUPED, statuses=UNANSWERED)
    feedback = get_feedback_store().recent(MAX_GROUPED, rating="down")
    records = [{**row, "kind": "question"} for row in questions] + [{**row, "kind": "feedback"} for row in feedback]
    groups = group_similar(row for row in records if row["review"] != "duzeltildi")
    return {"items": [summarize(group) for group in groups[:MAX_GROUPS]], "total": len(groups)}


@app.patch("/admin/groups", dependencies=[Depends(require_admin)])
def admin_track_group(payload: GroupTrackingRequest) -> Dict[str, int]:
    change = {"review": payload.review, "reason": payload.reason}
    changed = get_question_log().track_many(payload.question_ids, **change)
    changed += get_feedback_store().track_many(payload.feedback_ids, **change)
    return {"changed": len(changed)}


@app.get("/admin/candidates", dependencies=[Depends(require_admin)])
def admin_candidates() -> Dict[str, Any]:
    return {"items": get_candidate_store().all()}


@app.post("/admin/candidates", dependencies=[Depends(require_admin)], status_code=201)
def admin_add_candidate(payload: CandidateRequest) -> Dict[str, Any]:
    try:
        return get_candidate_store().add(**payload.model_dump(exclude={"no_personal_data"}))
    except PersonalDataError as exc:
        raise HTTPException(status_code=400, detail="Soruda kisisel bilgi var") from exc
    except DuplicateCandidate as exc:
        raise HTTPException(status_code=409, detail="Bu soru zaten test adayi") from exc


@app.delete("/admin/candidates/{candidate_id}", dependencies=[Depends(require_admin)])
def admin_delete_candidate(candidate_id: int) -> Dict[str, str]:
    if not get_candidate_store().delete(candidate_id):
        raise HTTPException(status_code=404, detail="Aday yok")
    return {"status": "ok"}


@app.get("/admin/candidates.json", dependencies=[Depends(require_admin)])
def admin_export_candidates() -> Response:
    return Response(
        json.dumps(get_candidate_store().export(), ensure_ascii=False, indent=2) + "\n",
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="test_candidates.json"', "Cache-Control": "no-store"},
    )


@app.get("/admin/stats", dependencies=[Depends(require_admin)])
def admin_stats() -> Dict[str, Any]:
    """Geri bildirim sayilari (en fazla 90 gun), son 30 gunun soru sayilari ve sistemdeki verinin durumu."""
    store = get_feedback_store()
    engine = get_engine()
    return {
        "feedback": {**store.summary(), "by_language": store.by_language(), "daily": store.daily(30)},
        "questions": get_question_log().summary(30),
        "data": {
            "documents": len({chunk.get("source_url", "") for chunk in engine.chunks}),
            "chunks": len(engine.chunks),
            "vectors": engine.vector_count,
            "last_crawled": max((str(chunk.get("cekim_tarihi") or "") for chunk in engine.chunks), default=""),
        },
        "model": engine.model_name,
        "active_sessions": len(_sessions),
    }


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/chat/stream", dependencies=[Depends(limit_questions)])
def chat_stream(payload: ChatRequest) -> StreamingResponse:
    """/chat ile ayni cevap, ama Server-Sent Events olarak adim adim.

    Olaylar: status (ne yapiliyor), evidence (incelenen kaynaklar), token (cevap parcasi),
    done (son cevap; /chat ile ayni bicim) ve hata olursa error.
    """
    bot = get_session(payload.session_id, payload.program_scope)

    async def stream() -> AsyncIterator[str]:
        # Bekleme olay dongusundedir: her acik akis FastAPI'nin 40 is parcacigindan birini tutsaydi, 40 kisi
        # cevap beklerken giris ve saglik kontrolu de siraya girerdi.
        loop = asyncio.get_running_loop()
        events: "asyncio.Queue[tuple[str, Any] | None]" = asyncio.Queue()

        def publish(item: "tuple[str, Any] | None") -> None:
            with suppress(RuntimeError):  # sunucu kapaniyor, dongu artik yok
                loop.call_soon_threadsafe(events.put_nowait, item)

        def work() -> None:
            try:
                result = _ask(bot, payload, on_event=lambda kind, data: publish((kind, data)))
                publish(("done", ChatResponse(**result).model_dump()))
            except Exception as exc:  # akis basladiktan sonra HTTP kodu degistirilemez; hata olay olarak gider
                publish(("error", {"detail": str(exc)}))
            finally:
                publish(None)

        Thread(target=work, daemon=True).start()
        while (item := await events.get()) is not None:
            yield _sse(*item)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

