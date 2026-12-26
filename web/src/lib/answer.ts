import type { Source } from "@/lib/api";

// Sunucu cevabın türünü "durum" alanında söyler. Alan yoksa (eski sürüm sunucu) tür, sabit
// metinlerinden tahmin edilir (core/prompts.py).

/**
 * answer:   belgeye dayanan cevap
 * noSource: belgelerde yanıt yok
 * clarify:  bot bölüm soruyor
 * quota:    dil modelinin dakikalık sınırı doldu (bir dakika sonra yeniden denenebilir)
 * quotaDaily: dil modelinin günlük kotası doldu (Pasifik gece yarısına kadar yeniden denemek boşuna)
 * busy:     dil modeline ulaşılamadı
 * plain:    selamlaşma gibi, belgeye dayanmayan cevap
 */
export type AnswerKind = "answer" | "noSource" | "clarify" | "quota" | "quotaDaily" | "busy" | "plain";

const SERVER_KINDS: Record<string, AnswerKind> = {
  yanit: "answer",
  kaynak_yok: "noSource",
  bolum_gerekli: "clarify",
  kota: "quota",
  kesinti: "busy",
  sohbet: "plain",
};

const MARKERS: [AnswerKind, string[]][] = [
  ["busy", ["dil modeline ulaşılamıyor", "language model that writes answers cannot be reached"]],
  ["clarify", ["bölüm/program belirterek tekrar", "ask again and mention your department"]],
  [
    "noSource",
    [
      "bilgiye ulaşılamadım",
      "kesin bir cevap veremiyorum",
      "could not find this information in the official documents",
      "could not find a clear official source",
    ],
  ],
];

export function answerKind(text: string, sources: Source[], status?: string, quotaType?: string | null): AnswerKind {
  if (status === "kota" && quotaType === "gunluk") return "quotaDaily";
  const known = status ? SERVER_KINDS[status] : undefined;
  if (known) return known;
  const normalized = text.toLocaleLowerCase("tr-TR").replace(/ı/g, "i");
  for (const [kind, markers] of MARKERS) {
    if (markers.some((marker) => normalized.includes(marker.toLocaleLowerCase("tr-TR").replace(/ı/g, "i")))) return kind;
  }
  return sources.length ? "answer" : "plain";
}

const GREETING = /^\s*(?:Sayın öğrencimiz|Dear student),?\s*/i;
// Sunucu cevabın sonuna kaynak listesini yazıyla da ekliyor; ekranda ayrı liste olduğu için tekrarlanmaz.
const TRAILING_SOURCES = /\n\s*(?:Dayanak|Sources):\s*\[[\s\S]*$/;
const CITATION = /\[\s*((?:Kaynak|Source)\s*\d+(?:\s*[,;]\s*(?:Kaynak|Source)?\s*\d+)*)\s*\]/gi;

/** Cevabı ekranda okunacak metne çevirir. Saklanan ve geri bildirimle giden metin değişmez. */
export function displayText(text: string): string {
  return text.replace(TRAILING_SOURCES, "").replace(GREETING, "").trim();
}

// Yazı harf harf açılırken sonda kalan yarım etiket: "[", "[Kayn", "[Kaynak 2, Kay".
const OPEN_CITATION = /\s*\[(?:\s*[KS][^\]\n]{0,60})?$/i;

/**
 * [Kaynak 2] etiketlerini, tıklanınca kaynağa giden bağlantılara çevirir. Yarım etiket, tamamlanana
 * kadar gösterilmez; bu yüzden ekrana o an çıkan metne uygulanır (Markdown.tsx).
 */
export function linkCitations(text: string): string {
  return text.replace(OPEN_CITATION, "").replace(CITATION, (_, inner: string) =>
    (inner.match(/\d+/g) ?? []).map((number) => `[${number}](#kaynak-${number})`).join(""),
  );
}

/** Kopyalanan metin: kaynak numaraları ve belge adresleriyle birlikte, düz yazı. */
export function copyText(text: string, sources: Source[]): string {
  const list = sources.map((source) => `[${source.number}] ${source.title}\n${source.url}`).join("\n");
  const body = displayText(text).replace(CITATION, (_, inner: string) => `[${(inner.match(/\d+/g) ?? []).join(", ")}]`);
  return list ? `${body}\n\n${list}` : body;
}

/**
 * Gemini'nin günlük kotası Pasifik saatiyle gece yarısı yenilenir. Türkiye (UTC+3) karşılığı kışın
 * 11.00, ABD yaz saatinde (Mart-Kasım) 10.00. Tarayıcının saat dilimi veritabanından okunur;
 * okunamazsa kış saati varsayılır. Sunucudaki karşılığı: core/prompts.py daily_quota_reset_hour.
 */
export function dailyQuotaResetHour(now: Date = new Date()): number {
  try {
    const part = new Intl.DateTimeFormat("en-US", { timeZone: "America/Los_Angeles", timeZoneName: "shortOffset" })
      .formatToParts(now)
      .find((item) => item.type === "timeZoneName")?.value;
    const match = part?.match(/GMT([+-]\d+)/);
    if (match) return 3 - Number(match[1]); // Pasifik gece yarısı = UTC -offset saat; Türkiye = UTC+3
  } catch {
    // eski tarayıcı: aşağıdaki varsayılan
  }
  return 11;
}
