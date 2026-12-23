import { useI18n } from "../i18n.jsx";

export default function LoadingState({ stage }) {
  const { t, language } = useI18n();
  const sources = stage?.sources || [];

  return (
    <div className="loading-state" role="status" aria-live="polite">
      <div className="loading-copy">
        {/* Sunucunun adım metinleri Türkçe; İngilizce arayüzde genel metin gösterilir. */}
        <span>{(language === "tr" && stage?.text) || t("loading.default")}</span>
        <small>
          {sources.length
            ? t("loading.reviewed", {
                list: `${sources.slice(0, 3).join(" · ")}${sources.length > 3 ? " …" : ""}`,
              })
            : t("loading.checking")}
        </small>
      </div>
      <div className="loading-dots" aria-hidden="true">
        <span />
        <span />
        <span />
      </div>
    </div>
  );
}
