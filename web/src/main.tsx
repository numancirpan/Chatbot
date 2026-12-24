import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "@/App";
import { I18nProvider } from "@/i18n";
import { applyTheme, initialTheme, installPalette, ThemeProvider } from "@/lib/theme";
import "@/index.css";

// Renkler ve tema ilk çizimden önce yerleşir; sayfa açılırken yanlış renk görünmez.
installPalette();
applyTheme(initialTheme());

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ThemeProvider>
      <I18nProvider>
        <App />
      </I18nProvider>
    </ThemeProvider>
  </StrictMode>,
);
