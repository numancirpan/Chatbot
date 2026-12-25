import type { QuestionItem as Item, QuestionStatus } from "@/admin/api";
import { UNANSWERED } from "@/admin/question-filters";
import { SourceLinks } from "@/admin/SourceLinks";
import { site } from "@/config/site";
import { useI18n } from "@/i18n";
import type { StringKey } from "@/i18n/strings";
import { cn } from "@/lib/utils";

/** Sunucudaki durum değerlerinin paneldeki adları (core/chatbot.py last_status ve api.py "hata"). */
export const STATUS_LABELS: Record<QuestionStatus, StringKey> = {
  yanit: "status.answer",
  kaynak_yok: "status.noSource",
  bolum_gerekli: "status.clarify",
  kota: "status.quota",
  kesinti: "status.busy",
  hata: "status.error",
  sohbet: "status.plain",
};

/** Bir soru kaydı. Cevap metni saklanmadığı için gösterilemez; onun yerine belgeler listelenir. */
export function QuestionItem({ item }: { item: Item }) {
  const { t, pick, language } = useI18n();
  const program = site.programs.find(({ value }) => value === item.program);
  const unanswered = UNANSWERED.includes(item.status);
  const seconds = (item.duration_ms / 1000).toLocaleString(language, { maximumFractionDigits: 1 });
  return (
    <>
      <p className="flex flex-wrap items-center gap-x-3 text-sm text-muted-foreground">
        <span className={cn("font-semibold", unanswered ? "text-destructive" : "text-foreground")}>{t(STATUS_LABELS[item.status])}</span>
        <time dateTime={item.created_at}>
          {new Date(item.created_at).toLocaleString(language, { dateStyle: "medium", timeStyle: "short" })}
        </time>
        <span>{program ? pick(program.label) : item.program}</span>
        <span className="uppercase">{item.language}</span>
        <span>{t("admin.seconds", { n: seconds })}</span>
      </p>
      <p className="font-semibold break-words whitespace-pre-wrap">{item.query}</p>
      {item.sources.length ? (
        <details>
          <summary className="flex min-h-11 cursor-pointer items-center text-link underline underline-offset-4">
            {t(unanswered ? "admin.reviewed" : "admin.cited", { n: item.sources.length })}
          </summary>
          <SourceLinks urls={item.sources} />
        </details>
      ) : unanswered ? (
        <p className="text-sm text-muted-foreground">{t("admin.noneReviewed")}</p>
      ) : null}
    </>
  );
}
