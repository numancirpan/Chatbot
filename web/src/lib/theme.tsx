import { createContext, use, useEffect, useMemo, useState, type ReactNode } from "react";
import { site, type Palette } from "@/config/site";
import { readItem, writeItem } from "@/lib/storage";

export type Theme = "light" | "dark";

const kebab = (name: string) => name.replace(/[A-Z]/g, (letter) => `-${letter.toLowerCase()}`);
const toCss = (palette: Palette) =>
  Object.entries(palette)
    .map(([name, color]) => `--${kebab(name)}:${color}`)
    .join(";");

/** Ayar dosyasındaki renkleri CSS değişkenlerine çevirir. İlk çizimden önce bir kez çağrılır. */
export function installPalette(): void {
  const style = document.createElement("style");
  style.textContent = `:root{${toCss(site.colors.light)}}:root.dark{${toCss(site.colors.dark)}}`;
  document.head.append(style);
}

export function initialTheme(): Theme {
  const saved = readItem("tema");
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function applyTheme(theme: Theme): void {
  document.documentElement.classList.toggle("dark", theme === "dark");
  document.documentElement.style.colorScheme = theme;
}

const ThemeContext = createContext<{ theme: Theme; toggle: () => void } | null>(null);

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState(initialTheme);
  useEffect(() => applyTheme(theme), [theme]);

  const value = useMemo(
    () => ({
      theme,
      toggle: () => {
        const next = theme === "dark" ? "light" : "dark";
        writeItem("tema", next); // yalnızca kullanıcı seçince saklanır; yoksa cihazın teması izlenir
        setTheme(next);
      },
    }),
    [theme],
  );
  return <ThemeContext value={value}>{children}</ThemeContext>;
}

export function useTheme() {
  const context = use(ThemeContext);
  if (!context) throw new Error("useTheme, ThemeProvider içinde kullanılmalı");
  return context;
}
