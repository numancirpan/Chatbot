import { describe, expect, it } from "vitest";
import { openPrograms, site, type Palette } from "@/config/site";
import { STRINGS } from "@/i18n/strings";

function luminance(hex: string): number {
  const channel = (start: number) => {
    const value = parseInt(hex.slice(start, start + 2), 16) / 255;
    return value <= 0.03928 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5);
}

function contrast(a: string, b: string): number {
  const [light, dark] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (light! + 0.05) / (dark! + 0.05);
}

// Ekranda gerçekten üst üste gelen yazı ve zemin renkleri.
const TEXT_PAIRS: [keyof Palette, keyof Palette][] = [
  ["foreground", "background"],
  ["foreground", "sidebar"],
  ["foreground", "card"],
  ["foreground", "userBubble"],
  ["mutedForeground", "background"],
  ["mutedForeground", "sidebar"],
  ["mutedForeground", "card"],
  ["mutedForeground", "userBubble"],
  ["link", "background"],
  ["link", "card"],
  ["primaryForeground", "primary"],
  ["userBubbleForeground", "userBubble"],
  ["tagForeground", "tag"],
  ["noticeForeground", "notice"],
  ["destructive", "background"],
  ["destructive", "card"],
  ["destructiveForeground", "destructive"],
  ["heroForeground", "hero"],
  ["heroMuted", "hero"],
  ["heroMuted", "sceneFar"],
];

describe("ayar dosyası", () => {
  for (const theme of ["light", "dark"] as const) {
    it.each(TEXT_PAIRS)(`${theme}: %s / %s kontrastı WCAG AA (4,5) üstünde`, (text, ground) => {
      const palette = site.colors[theme];
      expect(contrast(palette[text], palette[ground])).toBeGreaterThanOrEqual(4.5);
    });
  }

  it("4 ile 6 arasında örnek soru var ve hepsi iki dilde dolu", () => {
    expect(site.sampleQuestions.length).toBeGreaterThanOrEqual(4);
    expect(site.sampleQuestions.length).toBeLessThanOrEqual(6);
    for (const { topic, question } of site.sampleQuestions) {
      for (const text of [topic.tr, topic.en, question.tr, question.en]) expect(text.trim()).not.toBe("");
    }
  });

  it("varsayılan bölüm listede ve hiçbir bölüm iki kez yok", () => {
    const values = site.programs.map((program) => program.value);
    expect(values).toContain(site.defaultProgram);
    expect(new Set(values).size).toBe(values.length);
  });

  it("testi geçmemiş bölüm öğrenciye gösterilmez, varsayılan bölüm açıktır", () => {
    expect(openPrograms.every((program) => !program.closed)).toBe(true);
    expect(openPrograms.map((program) => program.value)).toContain(site.defaultProgram);
    expect(openPrograms.length).toBe(site.programs.filter((program) => !program.closed).length);
  });

  it("Türkçe ve İngilizce metinlerde aynı yer tutucular var", () => {
    const slots = (text: string) => (text.match(/\{\w+\}/g) ?? []).sort();
    for (const key of Object.keys(STRINGS.tr) as (keyof typeof STRINGS.tr)[]) {
      expect(slots(STRINGS.en[key]), key).toEqual(slots(STRINGS.tr[key]));
    }
  });
});
