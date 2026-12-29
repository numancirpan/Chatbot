import { lazy, StrictMode, Suspense, useSyncExternalStore } from "react";
import { createRoot } from "react-dom/client";
import { App } from "@/App";
import { I18nProvider } from "@/i18n";
import { applyTheme, initialTheme, installPalette, ThemeProvider } from "@/lib/theme";
import "@/index.css";

// Renkler ve tema ilk çizimden önce yerleşir; sayfa açılırken yanlış renk görünmez.
installPalette();
applyTheme(initialTheme());

// Yönetim paneli yalnızca #/yonetim adresinde ve o zaman indirilir; öğrencinin sayfasını büyütmez.
// Adres # ile başladığı için statik sunucuda ek yönlendirme ayarı gerekmez.
const AdminPage = lazy(() => import("@/admin/AdminPage"));
// Gizlilik metni de öyle: yalnızca #/gizlilik açılınca indirilir.
const PrivacyPage = lazy(() => import("@/components/PrivacyPage"));
const onHash = (listener: () => void) => {
  window.addEventListener("hashchange", listener);
  return () => window.removeEventListener("hashchange", listener);
};

function Root() {
  const hash = useSyncExternalStore(onHash, () => window.location.hash);
  const Page = hash === "#/yonetim" ? AdminPage : hash === "#/gizlilik" ? PrivacyPage : null;
  if (!Page) return <App />;
  return (
    <Suspense>
      <Page />
    </Suspense>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ThemeProvider>
      <I18nProvider>
        <Root />
      </I18nProvider>
    </ThemeProvider>
  </StrictMode>,
);
