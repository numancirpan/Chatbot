import { useI18n } from "@/i18n";

/** Gizlilik sayfasının bağlantısı. Yeni sekmede açılır: aynı sekmede açılsa yazılmakta olan yanıt kesilirdi. */
export function PrivacyLink() {
  const { t } = useI18n();
  return (
    <a href="#/gizlilik" target="_blank" rel="noopener" className="font-semibold whitespace-nowrap text-link underline underline-offset-2">
      {t("privacy.link")}
      <span className="sr-only"> ({t("sources.newTab")})</span>
    </a>
  );
}
