import { WifiOffIcon } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { useI18n } from "@/i18n";
import { checkHealth } from "@/lib/api";

/** Açılışta sunucuya ulaşılamıyorsa, kullanıcı soru yazmadan önce bunu söyler. */
export function OfflineBanner() {
  const { t } = useI18n();
  const [offline, setOffline] = useState(false);
  const check = useCallback(() => {
    checkHealth().then(
      () => setOffline(false),
      () => setOffline(true),
    );
  }, []);
  useEffect(check, [check]);

  if (!offline) return null;
  return (
    <div
      role="alert"
      className="flex shrink-0 items-center justify-center gap-2.5 border-b border-notice-border bg-notice px-4 text-[0.9375rem] text-notice-foreground"
    >
      <WifiOffIcon className="size-4.5 shrink-0" aria-hidden />
      <span className="py-2">{t("offline.body")}</span>
      <button type="button" onClick={check} className="min-h-11 rounded-lg px-2 font-semibold underline underline-offset-2">
        {t("error.retry")}
      </button>
    </div>
  );
}
