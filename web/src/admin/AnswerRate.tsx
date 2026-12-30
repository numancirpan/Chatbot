import type { Stats } from "@/admin/api";
import { Figure, Figures } from "@/admin/Figure";
import { formatSeconds } from "@/admin/seconds";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/i18n";

/** Son 30 günde soruların ne kadarı cevaplandı. Oranı sunucu hesaplar (core/question_log.py summary). */
export function AnswerRate({ questions, onShowUnanswered }: { questions: Stats["questions"]; onShowUnanswered: () => void }) {
  const { t, language } = useI18n();
  const number = (value = 0) => value.toLocaleString(language);
  const { answered, unanswered, answer_rate: rate, first_token_p90_ms: firstWord, by_status: counts } = questions;
  return (
    <section aria-label={t("admin.questions")} className="space-y-3">
      <Figures className="grid-cols-3">
        <Figure label={t("admin.answerRate", { days: questions.days })} className="col-span-3">
          <span className="flex flex-wrap items-baseline gap-x-3">
            <span className="text-3xl">
              {rate === null ? "–" : rate.toLocaleString(language, { style: "percent", maximumFractionDigits: 0 })}
            </span>
            <span className="font-normal text-muted-foreground">
              {t("admin.answerCount", { total: number(answered + unanswered), answered: number(answered) })}
            </span>
          </span>
        </Figure>
        {firstWord ? (
          <Figure label={t("admin.firstWord")} className="col-span-3">
            {t("admin.firstWordP90", { n: formatSeconds(firstWord, language) })}
          </Figure>
        ) : null}
        <Figure label={t("status.quota")}>{number(counts.kota)}</Figure>
        <Figure label={t("status.busy")}>{number(counts.kesinti)}</Figure>
        <Figure label={t("status.error")}>{number(counts.hata)}</Figure>
      </Figures>
      <p className="text-sm text-muted-foreground">{t("admin.rateNote")}</p>
      {unanswered ? (
        <Button variant="outline" onClick={onShowUnanswered}>
          {t("admin.showUnanswered", { n: number(unanswered) })}
        </Button>
      ) : null}
    </section>
  );
}
