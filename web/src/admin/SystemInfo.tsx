import type { Stats } from "@/admin/api";
import { Figure, Figures } from "@/admin/Figure";
import { useI18n } from "@/i18n";

/** Sistem sekmesi: botun dayandığı verinin büyüklüğü, son tarama günü ve cevabı yazan model. */
export function SystemInfo({ stats }: { stats: Stats }) {
  const { t, language } = useI18n();
  const number = (value: number) => value.toLocaleString(language);
  const crawled = new Date(stats.data.last_crawled);
  return (
    <Figures className="grid-cols-2">
      <Figure label={t("admin.documents")}>{number(stats.data.documents)}</Figure>
      <Figure label={t("admin.chunks")}>{number(stats.data.chunks)}</Figure>
      <Figure label={t("admin.crawled")}>
        {Number.isNaN(crawled.getTime()) ? "–" : crawled.toLocaleDateString(language, { dateStyle: "medium" })}
      </Figure>
      <Figure label={t("admin.model")}>{stats.model || "–"}</Figure>
    </Figures>
  );
}
