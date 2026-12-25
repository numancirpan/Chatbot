import { ApiError, request } from "@/lib/api";

// Yönetim uçları: POST /admin/login, /admin/logout; GET /admin/stats, /admin/feedback, /admin/questions
// (.csv ile dosya olarak) ve bir kaydın iş takibi için PATCH /admin/feedback/{id}, /admin/questions/{id}.
// Jeton yalnızca bu sekmede (sessionStorage) durur; sekme kapanınca yeniden giriş gerekir.
const TOKEN_KEY = "yonetim-jetonu";

export type Review = "yeni" | "incelendi" | "duzeltildi";

/** Yöneticinin kayda verdiği iş durumu ve not; soru ve geri bildirimde aynıdır. */
export interface Tracking {
  review: Review;
  admin_note: string;
}

export interface FeedbackItem extends Tracking {
  id: number;
  created_at: string;
  rating: "up" | "down";
  query: string;
  answer: string;
  note: string;
  sources: string[];
  language: string;
  model: string;
}

export type QuestionStatus = "yanit" | "kaynak_yok" | "bolum_gerekli" | "kota" | "kesinti" | "hata" | "sohbet";

export interface QuestionItem extends Tracking {
  id: number;
  created_at: string;
  query: string;
  status: QuestionStatus;
  /** config/site.ts içindeki bölüm değeri; boşsa bölüm seçilmeden sorulmuştur. */
  program: string;
  language: string;
  duration_ms: number;
  /** Cevabın kaynakları; cevap bulunamadıysa modelin incelediği belgeler. */
  sources: string[];
}

export interface Page<T> {
  items: T[];
  next_before_id: number | null;
}

export interface Stats {
  feedback: { total: number; up: number; down: number; daily: { day: string; up: number; down: number }[] };
  questions: {
    days: number;
    by_status: Partial<Record<QuestionStatus, number>>;
    answered: number;
    unanswered: number;
    /** Orana giren soru yoksa null. */
    answer_rate: number | null;
  };
  data: { documents: number; chunks: number; last_crawled: string };
  model: string;
}

export type Rating = "up" | "down" | null;

function read(): string | null {
  try {
    return sessionStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

// sessionStorage kapalıysa (gizli mod) jeton sayfa yenilenene kadar bellekte kalır.
let token = read();

function setToken(value: string | null): void {
  token = value;
  try {
    if (value) sessionStorage.setItem(TOKEN_KEY, value);
    else sessionStorage.removeItem(TOKEN_KEY);
  } catch {
    // bellekteki yeterli
  }
}

export const hasToken = () => token !== null;

async function send(path: string, init: RequestInit = {}): Promise<Response> {
  try {
    return await request(path, { ...init, headers: { ...init.headers, Authorization: `Bearer ${token ?? ""}` } });
  } catch (error) {
    if (error instanceof ApiError && error.status === 401) setToken(null);
    throw error;
  }
}

const call = async <T>(path: string, init?: RequestInit) => (await (await send(path, init)).json()) as T;

const track = <T>(path: string, change: Partial<Tracking>) =>
  call<T>(path, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(change) });

/** null ve boş metin o süzgecin olmadığı anlamına gelir; bölümde boş metin geçerli olduğu için ayrı eklenir. */
function params(filters: Record<string, string | null>): URLSearchParams {
  return new URLSearchParams(Object.entries(filters).filter((entry): entry is [string, string] => Boolean(entry[1])));
}

function paged(query: URLSearchParams, beforeId: number | null): URLSearchParams {
  query.set("limit", "20");
  if (beforeId) query.set("before_id", String(beforeId));
  return query;
}

export async function login(password: string): Promise<void> {
  const response = await request("/admin/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ password }),
  });
  setToken(((await response.json()) as { token: string }).token);
}

export async function logout(): Promise<void> {
  await call("/admin/logout", { method: "POST" }).catch(() => undefined);
  setToken(null);
}

export const getStats = () => call<Stats>("/admin/stats");

export interface FeedbackQuery {
  rating: Rating;
  review: Review | null;
  q: string;
}

const feedbackParams = ({ rating, review, q }: FeedbackQuery) => params({ rating, review, q });

export const getFeedback = (query: FeedbackQuery, beforeId: number | null = null) =>
  call<Page<FeedbackItem>>(`/admin/feedback?${paged(feedbackParams(query), beforeId)}`);
export const getFeedbackCsv = async (query: FeedbackQuery) => (await send(`/admin/feedback.csv?${feedbackParams(query)}`)).blob();
export const trackFeedback = (id: number, change: Partial<Tracking>) => track<FeedbackItem>(`/admin/feedback/${id}`, change);

/** since dahil, until hariçtir. program: null hepsi, "" bölüm seçilmeden sorulanlar. */
export interface QuestionQuery {
  statuses: QuestionStatus[];
  program: string | null;
  language: string | null;
  since: string | null;
  until: string | null;
  review: Review | null;
  q: string;
}

function questionParams({ statuses, program, ...rest }: QuestionQuery): URLSearchParams {
  const query = params(rest);
  for (const status of statuses) query.append("status", status);
  if (program !== null) query.set("program", program);
  return query;
}

export const getQuestions = (query: QuestionQuery, beforeId: number | null = null) =>
  call<Page<QuestionItem>>(`/admin/questions?${paged(questionParams(query), beforeId)}`);
export const getQuestionsCsv = async (query: QuestionQuery) => (await send(`/admin/questions.csv?${questionParams(query)}`)).blob();
export const trackQuestion = (id: number, change: Partial<Tracking>) => track<QuestionItem>(`/admin/questions/${id}`, change);
