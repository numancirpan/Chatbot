import { ApiError, request } from "@/lib/api";

// Yönetim uçları: POST /admin/login, /admin/logout ve GET /admin/feedback, /admin/questions, /admin/stats.
// Jeton yalnızca bu sekmede (sessionStorage) durur; sekme kapanınca yeniden giriş gerekir.
const TOKEN_KEY = "yonetim-jetonu";

export interface FeedbackItem {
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

export interface QuestionItem {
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

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
  try {
    const response = await request(path, { ...init, headers: { ...init.headers, Authorization: `Bearer ${token ?? ""}` } });
    return (await response.json()) as T;
  } catch (error) {
    if (error instanceof ApiError && error.status === 401) setToken(null);
    throw error;
  }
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

export function getFeedback(rating: Rating, beforeId: number | null = null): Promise<Page<FeedbackItem>> {
  const query = new URLSearchParams({ limit: "20" });
  if (rating) query.set("rating", rating);
  if (beforeId) query.set("before_id", String(beforeId));
  return call<Page<FeedbackItem>>(`/admin/feedback?${query.toString()}`);
}

/** null ya da boş liste: o süzgeç yok. since dahil, until hariçtir. */
export interface QuestionQuery {
  statuses: QuestionStatus[];
  program: string | null;
  language: string | null;
  since: string | null;
  until: string | null;
}

export function getQuestions({ statuses, ...filters }: QuestionQuery, beforeId: number | null = null): Promise<Page<QuestionItem>> {
  const query = new URLSearchParams({ limit: "20" });
  for (const status of statuses) query.append("status", status);
  for (const [name, value] of Object.entries(filters)) if (value !== null) query.set(name, value);
  if (beforeId) query.set("before_id", String(beforeId));
  return call<Page<QuestionItem>>(`/admin/questions?${query.toString()}`);
}
