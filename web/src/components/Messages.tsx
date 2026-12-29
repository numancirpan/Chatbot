import { ActionBarPrimitive, MessagePrimitive } from "@assistant-ui/react";
import { CheckIcon, CircleAlertIcon, CopyIcon, InfoIcon, RefreshCwIcon } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import type { AssistantMessage } from "@/chat/store";
import { FeedbackButtons, FeedbackNote, useFeedback } from "@/components/Feedback";
import { Markdown } from "@/components/Markdown";
import { ContactCard, Suggestions } from "@/components/NextSteps";
import { Sources } from "@/components/Sources";
import { Button, buttonVariants } from "@/components/ui/button";
import { useI18n } from "@/i18n";
import { copyText, dailyQuotaResetHour } from "@/lib/answer";

export function UserMessage() {
  return (
    <MessagePrimitive.Root className="flex justify-end">
      <div className="max-w-[84%] rounded-2xl rounded-br-sm bg-user-bubble px-4 py-2.5 leading-snug break-words whitespace-pre-wrap text-user-bubble-foreground">
        <MessagePrimitive.Parts />
      </div>
    </MessagePrimitive.Root>
  );
}

const SLOW_AFTER = 12_000;

/** Cevap başlamadan önceki bekleme: hangi adımda olduğu ve incelenen belgeler. */
function Waiting({ stage }: { stage: AssistantMessage["stage"] }) {
  const { t } = useI18n();
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setSlow(true), SLOW_AFTER);
    return () => clearTimeout(timer);
  }, []);
  const label =
    stage?.step === "read" ? t("stage.read", { n: stage.titles.length }) : stage?.step === "write" ? t("stage.write") : t("stage.search");
  return (
    <div className="flex gap-3">
      <span aria-hidden className="mt-2 flex h-3 shrink-0 items-center gap-1">
        {[0, 150, 300].map((delay) => (
          <span key={delay} className="size-2 animate-pulse rounded-full bg-link" style={{ animationDelay: `${delay}ms` }} />
        ))}
      </span>
      <div className="min-w-0">
        <p>{label}</p>
        {stage?.step === "read" ? (
          <p className="line-clamp-2 text-sm text-muted-foreground">{stage.titles.slice(0, 3).join(" · ")}</p>
        ) : null}
        {slow ? <p className="text-sm text-muted-foreground">{t("stage.slow")}</p> : null}
      </div>
    </div>
  );
}

function Notice({ title, children, action }: { title?: string; children: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex gap-2.5 rounded-xl border border-notice-border bg-notice px-3 py-2.5 text-[0.9375rem] leading-snug text-notice-foreground">
      <InfoIcon className="mt-px size-5 shrink-0" aria-hidden />
      <div className="min-w-0 flex-1">
        {title ? <p className="font-semibold">{title}</p> : null}
        <p>{children}</p>
        {action}
      </div>
    </div>
  );
}

const Retry = () => {
  const { t } = useI18n();
  return (
    <ActionBarPrimitive.Reload className={buttonVariants({ variant: "outline", className: "mt-2.5 text-foreground" })}>
      <RefreshCwIcon />
      {t("error.retry")}
    </ActionBarPrimitive.Reload>
  );
};

function CopyButton({ message }: { message: AssistantMessage }) {
  const { t } = useI18n();
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(copyText(message.text, message.sources));
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };
  const label = t(copied ? "action.copied" : "action.copy");
  return (
    <Button variant="ghost" size="icon" aria-label={label} title={label} onClick={() => void copy().catch(() => undefined)}>
      {copied ? <CheckIcon /> : <CopyIcon />}
    </Button>
  );
}

/** isLast: yalnızca son cevap yeniden üretilebilir; öncekiler sonraki soruların dayanağıdır. */
/** Günlük kotanın yenilendiği Türkiye saati: Türkçede "11.00", İngilizcede "11:00". */
function quotaTime(language: string): string {
  const hour = dailyQuotaResetHour();
  return language === "en" ? `${hour}:00` : `${hour}.00`;
}

export function AnswerMessage({ message, isLast }: { message: AssistantMessage; isLast: boolean }) {
  const { t, language } = useI18n();
  const feedback = useFeedback(message);
  const kind = message.kind;
  const done = message.status === "done";
  const busy = done && (kind === "busy" || kind === "quota" || kind === "quotaDaily");
  // Hazır sorular yalnızca son cevabın altında durur; konuşma ilerleyince eskiler ekranı doldurmasın.
  const suggestions = done && isLast ? (message.suggestions ?? []) : [];

  return (
    <MessagePrimitive.Root className="space-y-3">
      {message.status === "running" && !message.text ? <Waiting stage={message.stage} /> : null}
      {busy ? (
        kind === "quotaDaily" ? (
          // Günlük kota dolduysa "Yeniden dene" düğmesi gösterilmez: aynı gün denemek işe yaramaz.
          <Notice title={t("quotaDaily.title")}>{t("quotaDaily.body", { time: quotaTime(language) })}</Notice>
        ) : (
          <Notice title={t(kind === "quota" ? "quota.title" : "busy.title")} action={isLast ? <Retry /> : null}>
            {t(kind === "quota" ? "quota.body" : "busy.body")}
          </Notice>
        )
      ) : (
        <MessagePrimitive.Parts components={{ Text: Markdown }} />
      )}
      {done && kind === "noSource" ? (
        <>
          {suggestions.length ? (
            <Suggestions title={t("next.nearby")} questions={suggestions} />
          ) : (
            <Notice title={t("sources.noneTitle")}>{t("sources.noneBody")}</Notice>
          )}
          {message.contact ? <ContactCard contact={message.contact} /> : null}
        </>
      ) : null}
      {done && kind === "plain" && !message.sources.length ? <p className="text-sm text-muted-foreground">{t("sources.none")}</p> : null}
      {/* Yanıt bulunamadıysa sunucunun yine de listelediği belgeler soruyla ilgili değildir. */}
      {kind === "noSource" ? null : <Sources messageId={message.id} sources={message.sources} />}

      {message.status === "stopped" ? (
        <div className="text-muted-foreground">
          <p>{t("stopped")}</p>
          {isLast ? <Retry /> : null}
        </div>
      ) : null}
      {message.status === "error" ? (
        <div role="alert" className="flex gap-2.5">
          <CircleAlertIcon className="mt-0.5 size-5 shrink-0 text-destructive" aria-hidden />
          <div>
            <p>{t(message.error === "network" ? "error.network" : "error.server")}</p>
            {isLast ? <Retry /> : null}
          </div>
        </div>
      ) : null}

      {done && !busy ? (
        <>
          <div className="-ml-3 flex">
            <CopyButton message={message} />
            {isLast ? (
              <ActionBarPrimitive.Reload
                className={buttonVariants({ variant: "ghost", size: "icon" })}
                aria-label={t("action.regenerate")}
                title={t("action.regenerate")}
              >
                <RefreshCwIcon />
              </ActionBarPrimitive.Reload>
            ) : null}
            <FeedbackButtons feedback={feedback} />
          </div>
          <FeedbackNote feedback={feedback} />
        </>
      ) : null}
      {kind === "answer" ? <Suggestions title={t("next.follow")} questions={suggestions} /> : null}
    </MessagePrimitive.Root>
  );
}
