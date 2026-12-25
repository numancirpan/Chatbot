import type { Stats } from "@/admin/api";

export type Day = Stats["feedback"]["daily"][number];

const DAY = 24 * 60 * 60 * 1000;

/**
 * Sunucu yalnızca kayıt olan günleri gönderir; grafikte boş günler de 0 olarak görünsün diye
 * aralık burada tamamlanır. Günler sunucudaki gibi UTC'dir. Bilgisayarın saati geride kalmışsa
 * bile son kayıt grafiğin dışına düşmez.
 */
export function lastDays(daily: Day[], count = 30, now = Date.now()): Day[] {
  const byDay = new Map(daily.map((day) => [day.day, day]));
  const end = Math.max(now, ...daily.map((day) => Date.parse(day.day)));
  return Array.from({ length: count }, (_, index) => {
    const day = new Date(end - (count - 1 - index) * DAY).toISOString().slice(0, 10);
    return byDay.get(day) ?? { day, up: 0, down: 0 };
  });
}

export function total(daily: Day[]): { up: number; down: number } {
  return daily.reduce((sum, day) => ({ up: sum.up + day.up, down: sum.down + day.down }), { up: 0, down: 0 });
}

/** Eksenin üst değeri: en büyük sayıyı kapsayan ilk yuvarlak sayı (1, 2, 5, 10, 20, 50, ...). */
export function axisMax(daily: Day[]): number {
  const largest = Math.max(1, ...daily.flatMap((day) => [day.up, day.down]));
  const power = 10 ** Math.floor(Math.log10(largest));
  return [1, 2, 5, 10].map((step) => step * power).find((value) => value >= largest)!;
}
