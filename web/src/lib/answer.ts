import type { Source } from "@/lib/api";

// Sunucu cevabın türünü ayrı bir alanla bildirmiyor; tür, sabit metinlerinden anlaşılıyor
// (core/prompts.py). API'ye bir durum alanı eklenirse bu dosyadaki tahmin kalkar.

/**
 * answer:   belgeye dayanan cevap
 * noSource: belgelerde yanıt yok
 * clarify:  bot bölüm soruyor
 * busy:     dil modeline ulaşılamadı (kota dolu ya da servis kapalı; ikisi ayırt edilemiyor)
 * plain:    selamlaşma gibi, belgeye dayanmayan cevap
 */
export type AnswerKind = "answer" | "noSource" | "clarify" | "busy" | "plain";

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

export function answerKind(text: string, sources: Source[]): AnswerKind {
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

/** [Kaynak 2] etiketlerini, tıklanınca kaynağa giden bağlantılara çevirir. */
export function linkCitations(text: string): string {
  return text.replace(CITATION, (_, inner: string) =>
    (inner.match(/\d+/g) ?? []).map((number) => `[${number}](#kaynak-${number})`).join(""),
  );
}

/** Kopyalanan metin: kaynak numaraları ve belge adresleriyle birlikte, düz yazı. */
export function copyText(text: string, sources: Source[]): string {
  const list = sources.map((source) => `[${source.number}] ${source.title}\n${source.url}`).join("\n");
  const body = displayText(text).replace(CITATION, (_, inner: string) => `[${(inner.match(/\d+/g) ?? []).join(", ")}]`);
  return list ? `${body}\n\n${list}` : body;
}
