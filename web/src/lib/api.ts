import type { Language } from "@/config/site";
import { answerKind, type AnswerKind } from "@/lib/answer";
import { browserId, readLimit, type QuestionLimit } from "@/lib/question-limit";
import { isTrial } from "@/lib/trial";

// Mevcut FastAPI uçlarının istemcisi: POST /chat/stream, /feedback, /reset-memory ve GET /health.
// Canlıda arayüz ve API aynı adreste (/api). Başka adres gerekirse derlerken VITE_API_BASE_URL verilir.
const BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "/api";

/** Belgenin cevapta dayanılan bir yeri. */
export interface Passage {
  /** Cevaptaki [Kaynak n] etiketinin numarası; aynı belgenin iki maddesi iki ayrı numara taşıyabilir. */
  number: number;
  /** Madde numarası; belge maddelere ayrılmıyorsa null. */
  article: string | null;
  /** Belgede birebir geçen cümle; sunucu doğrulayamadıysa null. */
  quote: string | null;
}

/** Sunucunun kaynaklar listesindeki bir belge. */
export interface Source {
  title: string;
  url: string;
  /** Cevaptaki [Kaynak n] etiketinin numarası. */
  number: number;
  /** Eski kayıtlı sohbetlerde yoktur. */
  passages?: Passage[];
}

/** Yanıt bulunamayınca başvurulacak birim. Resmî sayfada yazmayan alan null gelir. */
export interface Contact {
  unit: string;
  phone: string | null;
  extension: string | null;
  email: string | null;
  /** Bilginin yazdığı resmî sayfa ve o sayfaya bakılan gün (YYYY-AA-GG). */
  url: string;
  checked: string;
}

export interface Answer {
  text: string;
  sources: Source[];
  kind: AnswerKind;
  /** Hazır listeden devam soruları; yanıt bulunamadıysa yakın sorular. */
  suggestions: string[];
  contact: Contact | null;
}

/** network: sunucuya hiç ulaşılamadı. server: sunucu hata döndürdü ya da akış yarıda kesildi (status: HTTP kodu). */
export class ApiError extends Error {
  constructor(
    readonly kind: "network" | "server",
    readonly status?: number,
    /** Yalnızca soru sınırı dolduğunda (429): neden ve ne zamana kadar. */
    readonly limit?: QuestionLimit,
  ) {
    super(kind);
    this.name = "ApiError";
  }
}

export interface StreamHandlers {
  /** Sunucu bir adıma geçti ("Resmi kaynaklarda aranıyor", "Cevap yazılıyor"). */
  onStatus?: () => void;
  /** Bot bu başlıklı belgeleri inceliyor. */
  onEvidence?: (titles: string[]) => void;
  onToken?: (text: string) => void;
}

export interface ChatParams {
  query: string;
  sessionId: string;
  programScope: string;
  language: Language;
  signal?: AbortSignal;
}

export async function request(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(BASE + path, init);
  } catch (error) {
    if (init?.signal?.aborted) throw error; // kullanıcı durdurdu; hata değil
    throw new ApiError("network");
  }
  if (!response.ok) {
    const limit = response.status === 429 ? await readLimit(response) : undefined;
    throw new ApiError("server", response.status, limit);
  }
  return response;
}

const post = (path: string, body: unknown, signal?: AbortSignal, headers?: Record<string, string>) =>
  request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...headers },
    body: JSON.stringify(body),
    signal: signal ?? null,
  });

interface RawAnswer {
  cevap?: unknown;
  durum?: string;
  kota_turu?: string | null;
  kaynaklar?: {
    baslik?: string;
    kategori?: string;
    url?: string;
    kaynak_no?: number | null;
    dayanaklar?: { kaynak_no: number; madde: string | null; alinti: string | null }[];
  }[];
  oneriler?: string[];
  iletisim?: { birim: string; telefon: string | null; dahili: string | null; eposta: string | null; kaynak: string; kontrol: string } | null;
}

function toAnswer(raw: RawAnswer): Answer {
  if (typeof raw.cevap !== "string") throw new ApiError("server");
  const sources = (raw.kaynaklar ?? []).map((item, index) => ({
    title: item.baslik || item.kategori || item.url || "",
    url: item.url ?? "",
    number: item.kaynak_no ?? index + 1,
    passages: (item.dayanaklar ?? []).map(({ kaynak_no, madde, alinti }) => ({ number: kaynak_no, article: madde, quote: alinti })),
  }));
  const unit = raw.iletisim;
  return {
    text: raw.cevap,
    sources,
    kind: answerKind(raw.cevap, sources, raw.durum, raw.kota_turu),
    suggestions: raw.oneriler ?? [],
    contact: unit
      ? { unit: unit.birim, phone: unit.telefon, extension: unit.dahili, email: unit.eposta, url: unit.kaynak, checked: unit.kontrol }
      : null,
  };
}

/**
 * Server-Sent Events akışını olaylara böler. Bir olay birden çok ağ parçasına dağılabilir ya da
 * tek parçada birkaç olay gelebilir; olaylar boş satırla ayrılır.
 */
export async function* readEvents(stream: ReadableStream<Uint8Array>): AsyncGenerator<{ event: string; data: unknown }> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) return;
      buffer += decoder.decode(value, { stream: true });
      let end: number;
      while ((end = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        const event = /^event: (.*)$/m.exec(block)?.[1];
        const data = /^data: (.*)$/m.exec(block)?.[1];
        if (event && data !== undefined) yield { event, data: JSON.parse(data) };
      }
    }
  } finally {
    reader.releaseLock();
  }
}

/** Soruyu /chat/stream'e gönderir, ara olayları bildirir, "done" olayındaki son cevabı döndürür. */
export async function streamChat(params: ChatParams, handlers: StreamHandlers = {}): Promise<Answer> {
  const body = {
    query: params.query,
    session_id: params.sessionId,
    program_scope: params.programScope || null,
    language: params.language,
    ...(isTrial() && { deneme: true }),
  };
  const response = await post("/chat/stream", body, params.signal, { "X-Tarayici": browserId() });
  if (!response.body) throw new ApiError("server");

  try {
    for await (const { event, data } of readEvents(response.body)) {
      if (event === "status") handlers.onStatus?.();
      else if (event === "evidence") handlers.onEvidence?.(data as string[]);
      else if (event === "token") handlers.onToken?.(data as string);
      else if (event === "done") return toAnswer(data as RawAnswer);
      else if (event === "error") throw new ApiError("server");
    }
  } catch (error) {
    if (params.signal?.aborted || error instanceof ApiError) throw error;
    throw new ApiError("network"); // bağlantı akışın ortasında koptu
  }
  throw new ApiError("server"); // "done" gelmeden bitti
}

/** Beğenmeme nedeni; "" seçilmedi demektir. */
export type UserReason = "" | "yanlis" | "eksik" | "eski";

export interface FeedbackParams {
  rating: "up" | "down";
  user_reason: UserReason;
  query: string;
  answer: string;
  note: string;
  sources: string[];
  language: Language;
}

/** Sunucunun alan sınırlarını aşan metin kısaltılır; yoksa uzun bir cevabın beğenisi reddedilirdi. */
export async function sendFeedback(params: FeedbackParams): Promise<void> {
  await post("/feedback", {
    ...params,
    query: params.query.slice(0, 2000),
    answer: params.answer.slice(0, 8000),
    note: params.note.slice(0, 1000),
    sources: params.sources.slice(0, 10),
  });
}

/** Sunucunun bu sohbet için bellekte tuttuğu son mesajları siler. */
export async function resetMemory(sessionId: string, signal?: AbortSignal): Promise<void> {
  await post("/reset-memory", { session_id: sessionId }, signal);
}

export async function checkHealth(): Promise<void> {
  await request("/health");
}
