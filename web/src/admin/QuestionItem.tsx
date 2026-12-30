import { AnswerText } from "@/admin/AnswerText";
import type { QuestionItem as Item } from "@/admin/api";
import { Conversation } from "@/admin/Conversation";
import { UNANSWERED } from "@/admin/question-filters";
import { formatSeconds } from "@/admin/seconds";
import { SourceLinks } from "@/admin/SourceLinks";
import { STATUS_LABELS } from "@/admin/status-labels";
import { site } from "@/config/site";
import { useI18n } from "@/i18n";
import { cn } from "@/lib/utils";

/** Bir soru kaydı: soru, botun yanıtı, belgeler ve takip sorusuysa sohbetin geri kalanı. */
export function QuestionItem({ item, onExpired }: { item: Item; onExpired: () => void }) {
  const { t, pick, language } = useI18n();
  const program = site.programs.find(({ value }) => value === item.program);
  const unanswered = UNANSWERED.includes(item.status);
  const total = formatSeconds(item.duration_ms, language);
  return (
    <>
      <p className="flex flex-wrap items-center gap-x-3 text-sm text-muted-foreground">
        <span className={cn("font-semibold", unanswered ? "text-destructive" : "text-foreground")}>{t(STATUS_LABELS[item.status])}</span>
        <time dateTime={item.created_at}>
          {new Date(item.created_at).toLocaleString(language, { dateStyle: "medium", timeStyle: "short" })}
        </time>
        <span>{program ? pick(program.label) : item.program}</span>
        <span className="uppercase">{item.language}</span>
        <span>
          {item.first_token_ms == null
            ? t("admin.seconds", { n: total })
            : t("admin.firstWordAndTotal", { first: formatSeconds(item.first_token_ms, language), n: total })}
        </span>
      </p>
      <p className="font-semibold break-words whitespace-pre-wrap">{item.query}</p>
      <AnswerText item={item} />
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
      {item.conversation && item.conversation_size > 1 ? <Conversation item={item} onExpired={onExpired} /> : null}
    </>
  );
}
