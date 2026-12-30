import { readItem, writeItem } from "@/lib/storage";
import { createId } from "@/lib/utils";

/** Soru sınırı doldu (core/limits.py). network: sınır bu tarayıcının değil, aynı ağdaki herkesin. */
export interface QuestionLimit {
  reason: "minute" | "day" | "network";
  /** Yeni sorunun kabul edileceği an (ms). */
  until: number;
}

/** Sunucunun 429 cevabını okur; soru sınırı değilse (ör. yönetici girişindeki deneme sınırı) undefined. */
export async function readLimit(response: Response): Promise<QuestionLimit | undefined> {
  const body = (await response.json().catch(() => null)) as { detail?: Record<string, unknown> } | null;
  const { kod, kapsam, pencere, bekleme_sn: seconds } = body?.detail ?? {};
  if (kod !== "soru_siniri" || typeof seconds !== "number") return undefined;
  const reason = kapsam === "ag" ? "network" : pencere === "gun" ? "day" : "minute";
  return { reason, until: Date.now() + seconds * 1000 };
}

let current: string | null = null;

/**
 * Tarayıcı başına soru sınırının rastgele kimliği. Kim olduğunuzu söylemez ve sunucuda saklanmaz; yalnızca
 * soruları saymaya yarar. localStorage kapalıysa sayfa yenilenene kadar aynı kalır.
 */
export function browserId(): string {
  current ??= readItem("tarayici");
  if (!current) {
    current = createId();
    writeItem("tarayici", current);
  }
  return current;
}

type Unit = "seconds" | "minutes" | "hours";

/** Kalan süreyi okunur birimlere böler; yukarı yuvarlar ki süre bitmeden "0" görünmesin. */
export function remaining(ms: number): { unit: Unit; n: number; minutes: number } {
  const seconds = Math.max(1, Math.ceil(ms / 1000));
  if (seconds < 60) return { unit: "seconds", n: seconds, minutes: 0 };
  const minutes = Math.ceil(seconds / 60);
  if (minutes < 60) return { unit: "minutes", n: minutes, minutes: 0 };
  return { unit: "hours", n: Math.floor(minutes / 60), minutes: minutes % 60 };
}
