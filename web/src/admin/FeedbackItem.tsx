import { ThumbsDownIcon, ThumbsUpIcon } from "lucide-react";
import type { FeedbackItem as Item } from "@/admin/api";
import { SourceLinks } from "@/admin/SourceLinks";
import { useI18n } from "@/i18n";
import { displayText } from "@/lib/answer";
import { USER_REASONS } from "@/lib/user-reasons";
import { cn } from "@/lib/utils";

export function FeedbackItem({ item }: { item: Item }) {
  const { t, language } = useI18n();
  const reason = USER_REASONS.find(([value]) => value === item.user_reason);
  const Icon = item.rating === "up" ? ThumbsUpIcon : ThumbsDownIcon;
  return (
    <>
      <p className="flex flex-wrap items-center gap-x-3 text-sm text-muted-foreground">
        <span className={cn("inline-flex items-center gap-1.5 font-semibold", item.rating === "up" ? "text-link" : "text-destructive")}>
          <Icon className="size-4" aria-hidden />
          {t(item.rating === "up" ? "admin.up" : "admin.down")}
        </span>
        <time dateTime={item.created_at}>
          {new Date(item.created_at).toLocaleString(language, { dateStyle: "medium", timeStyle: "short" })}
        </time>
        <span className="uppercase">{item.language}</span>
        <span>{item.model}</span>
      </p>
      <p className="font-semibold break-words">{item.query}</p>
      {reason ? (
        <p>
          <span className="text-muted-foreground">{t("admin.userReason")}: </span>
          {t(reason[1])}
        </p>
      ) : null}
      {item.note ? (
        <p className="break-words whitespace-pre-wrap">
          <span className="text-muted-foreground">{t("admin.note")}: </span>
          {item.note}
        </p>
      ) : null}
      <details>
        <summary className="flex min-h-11 cursor-pointer items-center text-link underline underline-offset-4">
          {t("admin.showAnswer")}
        </summary>
        <p className="break-words whitespace-pre-wrap">{displayText(item.answer)}</p>
        <div className="mt-2">
          <SourceLinks urls={item.sources} />
        </div>
      </details>
    </>
  );
}
