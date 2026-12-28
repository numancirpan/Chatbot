import type { QuestionQuery, QuestionStatus, Review } from "@/admin/api";

/** Botun belge bulamadığı ya da bölümü sormak zorunda kaldığı sorular; sunucudaki orana giren cevapsızlar. */
export const UNANSWERED: QuestionStatus[] = ["kaynak_yok", "bolum_gerekli"];

/** Süzgeç formunun hali. Boş metin "hepsi" demektir; bölümde boş metin geçerli bir değer olduğu için null kullanılır. */
export interface QuestionFilters {
  status: "unanswered" | "all" | QuestionStatus;
  program: string | null;
  language: "" | "tr" | "en";
  from: string;
  to: string;
  review: Review | null;
  text: string;
}

export const ALL_VIEW: QuestionFilters = { status: "all", program: null, language: "", from: "", to: "", review: null, text: "" };
export const UNANSWERED_VIEW: QuestionFilters = { ...ALL_VIEW, status: "unanswered" };

/** Gün, yöneticinin kendi saatine göre başlar; sunucuya o an UTC olarak gider. */
function dayStart(day: string, plusDays = 0): string | null {
  const [year, month, date] = day.split("-").map(Number);
  if (!year || !month || !date) return null;
  const start = new Date(year, month - 1, date + plusDays);
  return Number.isNaN(start.getTime()) ? null : start.toISOString();
}

export function toQuery(filters: QuestionFilters): QuestionQuery {
  const { status } = filters;
  return {
    statuses: status === "all" ? [] : status === "unanswered" ? UNANSWERED : [status],
    program: filters.program,
    language: filters.language || null,
    since: dayStart(filters.from),
    until: dayStart(filters.to, 1), // seçilen son gün de dahil
    review: filters.review,
    q: filters.text,
  };
}
