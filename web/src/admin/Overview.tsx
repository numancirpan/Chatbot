import type { Stats } from "@/admin/api";
import { AnswerRate } from "@/admin/AnswerRate";
import { FeedbackChart } from "@/admin/FeedbackChart";
import { Figure, Figures } from "@/admin/Figure";
import { useI18n } from "@/i18n";

/** Özet sekmesi: cevaplanma oranı, geri bildirim sayıları ve son 30 günün grafiği. */
export function Overview({ stats, onShowUnanswered }: { stats: Stats; onShowUnanswered: () => void }) {
  const { t, language } = useI18n();
  const number = (value: number) => value.toLocaleString(language);
  return (
    <div className="space-y-8">
      <AnswerRate questions={stats.questions} onShowUnanswered={onShowUnanswered} />
      <section aria-label={t("admin.feedback")} className="space-y-4">
        <Figures className="grid-cols-2 sm:grid-cols-3">
          <Figure label={t("admin.total")} className="max-sm:col-span-2">
            {number(stats.feedback.total)}
          </Figure>
          <Figure label={t("admin.up")}>{number(stats.feedback.up)}</Figure>
          <Figure label={t("admin.down")}>{number(stats.feedback.down)}</Figure>
        </Figures>
        <FeedbackChart daily={stats.feedback.daily} />
        <p className="text-sm text-muted-foreground">{t("admin.ratingNote")}</p>
      </section>
    </div>
  );
}
