import { createContext, use, useEffect, useMemo, useState, type ReactNode } from "react";
import { site, type Language, type Localized } from "@/config/site";
import { STRINGS, type StringKey } from "@/i18n/strings";
import { readItem, writeItem } from "@/lib/storage";

export function translate(language: Language, key: StringKey, params: Record<string, string | number> = {}): string {
  return STRINGS[language][key].replace(/\{(\w+)\}/g, (_, name: string) => String(params[name] ?? ""));
}

export function initialLanguage(): Language {
  const saved = readItem("dil");
  if (saved === "tr" || saved === "en") return saved;
  const browser = navigator.language?.toLowerCase() ?? "";
  if (!browser) return site.defaultLanguage;
  return browser.startsWith("tr") ? "tr" : "en";
}

interface I18n {
  language: Language;
  setLanguage: (language: Language) => void;
  /** Arayüz metni. */
  t: (key: StringKey, params?: Record<string, string | number>) => string;
  /** Ayar dosyasındaki iki dilli metinlerden seçili dildekini verir. */
  pick: (text: Localized) => string;
}

const I18nContext = createContext<I18n | null>(null);

export function I18nProvider({ children }: { children: ReactNode }) {
  const [language, setLanguage] = useState(initialLanguage);

  useEffect(() => {
    document.documentElement.lang = language;
    document.title = `${site.university[language]} · ${site.assistantName[language]}`;
  }, [language]);

  const value = useMemo<I18n>(
    () => ({
      language,
      setLanguage: (next) => {
        writeItem("dil", next);
        setLanguage(next);
      },
      t: (key, params) => translate(language, key, params),
      pick: (text) => text[language],
    }),
    [language],
  );
  return <I18nContext value={value}>{children}</I18nContext>;
}

export function useI18n(): I18n {
  const context = use(I18nContext);
  if (!context) throw new Error("useI18n, I18nProvider içinde kullanılmalı");
  return context;
}
