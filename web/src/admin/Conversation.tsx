import { useCallback, useState } from "react";
import { AnswerText } from "@/admin/AnswerText";
import { getConversation, type QuestionItem } from "@/admin/api";
import { Failed, Loading } from "@/admin/LoadState";
import { STATUS_LABELS } from "@/admin/status-labels";
import { useLoad } from "@/admin/use-load";
import { useI18n } from "@/i18n";
import { cn } from "@/lib/utils";

interface Props {
  item: QuestionItem;
  onExpired: () => void;
}

/** "Peki yandal?" gibi takip soruları tek başına anlaşılmaz; aynı sohbetin tamamını yerinde açar. */
export function Conversation({ item, onExpired }: Props) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  return (
    <div>
      <button type="button" className="flex min-h-11 items-center text-link underline underline-offset-4" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? t("admin.conversationHide") : t("admin.conversation", { n: item.conversation_size })}
      </button>
      {open ? <Rows item={item} onExpired={onExpired} /> : null}
    </div>
  );
}

function Rows({ item, onExpired }: Props) {
  const { t, language } = useI18n();
  const load = useCallback(() => getConversation(item.conversation), [item.conversation]);
  const { data, failed, refresh } = useLoad(load, onExpired);
  if (failed) return <Failed onRetry={refresh} />;
  if (!data) return <Loading />;
  return (
    <ol aria-label={t("admin.conversationList")} className="divide-y">
      {data.map((row) => (
        <li
          key={row.id}
          aria-current={row.id === item.id || undefined}
          className={cn("space-y-1 border-l-[3px] py-3 pl-4", row.id === item.id && "border-l-primary")}
        >
          <p className="flex flex-wrap gap-x-3 text-sm text-muted-foreground">
            <time dateTime={row.created_at}>{new Date(row.created_at).toLocaleTimeString(language, { timeStyle: "short" })}</time>
            <span>{t(STATUS_LABELS[row.status])}</span>
          </p>
          <p className="font-semibold break-words whitespace-pre-wrap">{row.query}</p>
          <AnswerText item={row} />
        </li>
      ))}
    </ol>
  );
}
