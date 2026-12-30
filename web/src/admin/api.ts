import { ApiError, request, type UserReason } from "@/lib/api";

// Yönetim uçları: POST /admin/login, /admin/logout; GET /admin/stats, /admin/feedback, /admin/questions
// (.csv ile dosya olarak), /admin/groups, /admin/candidates; iş takibi için PATCH /admin/feedback/{id},
// /admin/questions/{id}, /admin/groups; test adayı için POST ve DELETE /admin/candidates.
// Jeton yalnızca bu sekmede (sessionStorage) durur; sekme kapanınca yeniden giriş gerekir.
const TOKEN_KEY = "yonetim-jetonu";

export type Review = "yeni" | "incelendi" | "duzeltildi";

export type Reason = "" | "belge_yok" | "arama_bulamadi" | "model_kacindi" | "cevap_yanlis" | "kapsam_disi";

/** Yöneticinin kayda verdiği iş durumu, not ve neden; soru ve geri bildirimde aynıdır. */
export interface Tracking {
  review: Review;
  admin_note: string;
  reason: Reason;
}

export interface FeedbackItem extends Tracking {
  id: number;
  created_at: string;
  rating: "up" | "down";
  /** Öğrencinin seçtiği neden; yöneticinin verdiği reason'dan ayrıdır. Beğenide ve eski kayıtlarda boştur. */
  user_reason: UserReason;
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
  /** Öğrencinin gördüğü metin. Sunucu hatasında ve yanıtlar kaydedilmeden önceki sorularda boştur. */
  answer: string;
  /** Aynı sohbetin sorularında aynı olan özet; oturum kimliği değildir. Eski kayıtlarda boştur. */
  conversation: string;
  /** Sohbetteki toplam soru sayısı. Kayıt değiştirilince (PATCH) dönmez, listedeki değer kalır. */
  conversation_size: number;
  /** config/site.ts içindeki bölüm değeri; boşsa bölüm seçilmeden sorulmuştur. */
  program: string;
  language: string;
  duration_ms: number;
  /** Öğrenci ilk kelimeyi kaç ms sonra gördü; sabit yanıtlarda ve ölçüm başlamadan önceki kayıtlarda null. */
  first_token_ms: number | null;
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
    /** İlk kelime 10 sorudan 9'unda en geç bu sürede geldi; ölçüm yoksa null. */
    first_token_p90_ms: number | null;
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

const write = <T>(method: "PATCH" | "POST", path: string, body: unknown) =>
  call<T>(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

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
  /** "" hepsi demektir. */
  user_reason: UserReason;
  review: Review | null;
  q: string;
}

const feedbackParams = ({ rating, user_reason, review, q }: FeedbackQuery) => params({ rating, user_reason, review, q });

export const getFeedback = (query: FeedbackQuery, beforeId: number | null = null) =>
  call<Page<FeedbackItem>>(`/admin/feedback?${paged(feedbackParams(query), beforeId)}`);
export const getFeedbackCsv = async (query: FeedbackQuery) => (await send(`/admin/feedback.csv?${feedbackParams(query)}`)).blob();
export const trackFeedback = (id: number, change: Partial<Tracking>) => write<FeedbackItem>("PATCH", `/admin/feedback/${id}`, change);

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
/** Bir sohbetin bütün soruları, soruldukları sırayla. */
export async function getConversation(conversation: string): Promise<QuestionItem[]> {
  const items: QuestionItem[] = [];
  let beforeId: number | null = null;
  do {
    const query = new URLSearchParams({ conversation, limit: "100", ...(beforeId ? { before_id: String(beforeId) } : {}) });
    const page: Page<QuestionItem> = await call(`/admin/questions?${query}`);
    items.push(...page.items);
    beforeId = page.next_before_id;
  } while (beforeId);
  return items.reverse();
}
export const getQuestionsCsv = async (query: QuestionQuery) => (await send(`/admin/questions.csv?${questionParams(query)}`)).blob();
export const trackQuestion = (id: number, change: Partial<Tracking>) => write<QuestionItem>("PATCH", `/admin/questions/${id}`, change);

/** Benzer cevapsız sorular ve beğenilmeyen yanıtlar. records en yeni birkaç kayıttır, kimlikler hepsidir. */
export interface Group {
  query: string;
  count: number;
  last_at: string;
  reason: Reason;
  question_ids: number[];
  feedback_ids: number[];
  records: (({ kind: "question" } & QuestionItem) | ({ kind: "feedback" } & FeedbackItem))[];
}

export interface GroupPage {
  items: Group[];
  /** Listelenmeyenler dahil grup sayısı. */
  total: number;
}

export const getGroups = () => call<GroupPage>("/admin/groups");
export const trackGroup = ({ question_ids, feedback_ids }: Group, change: { reason?: Reason; review?: Review }) =>
  write<{ changed: number }>("PATCH", "/admin/groups", { question_ids, feedback_ids, ...change });

export interface NewCandidate {
  query: string;
  expected_answer: string;
  /** Belgelerde cevap yoksa boş. */
  source_url: string;
  program: string;
  language: "tr" | "en";
  reason: Reason;
}

export interface Candidate extends NewCandidate {
  id: number;
  created_at: string;
}

export const getCandidates = () => call<{ items: Candidate[] }>("/admin/candidates");
export const getCandidatesJson = async () => (await send("/admin/candidates.json")).blob();
export const addCandidate = (candidate: NewCandidate & { no_personal_data: boolean }) =>
  write<Candidate>("POST", "/admin/candidates", candidate);
export const deleteCandidate = (id: number) => call(`/admin/candidates/${id}`, { method: "DELETE" });
