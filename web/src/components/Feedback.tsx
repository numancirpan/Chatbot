import { ThumbsDownIcon, ThumbsUpIcon } from "lucide-react";
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { useChat } from "@/chat/ChatProvider";
import type { AssistantMessage } from "@/chat/store";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/i18n";
import type { UserReason } from "@/lib/api";
import { USER_REASONS } from "@/lib/user-reasons";
import { cn } from "@/lib/utils";

/**
 * Beğeni durumu. Beğendim hemen gider; beğenmedim önce nedenini ve isteğe bağlı bir not sorar.
 * Gönderilen oy değiştirilemez: API'de değiştirme ucu yok, ikinci basış yeni kayıt açardı.
 */
export function useFeedback(message: AssistantMessage) {
  const { store } = useChat();
  const [noteOpen, setNoteOpen] = useState(false);
  const [state, setState] = useState<"idle" | "sending" | "failed">("idle");

  const send = async (rating: "up" | "down", note = "", reason: UserReason = "") => {
    setState("sending");
    try {
      await store.rate(message.id, rating, note, reason);
      setNoteOpen(false);
      setState("idle");
    } catch {
      setState("failed");
    }
  };
  return { noteOpen, setNoteOpen, state, send, given: message.feedback };
}

type Feedback = ReturnType<typeof useFeedback>;

export function FeedbackButtons({ feedback }: { feedback: Feedback }) {
  const { t } = useI18n();
  const { given, state, noteOpen, setNoteOpen, send } = feedback;
  const disabled = Boolean(given) || state === "sending";
  const chosen = "disabled:opacity-100 [&_svg]:fill-current text-link";
  return (
    <>
      <Button
        variant="ghost"
        size="icon"
        disabled={disabled}
        aria-pressed={given === "up"}
        aria-label={t("feedback.up")}
        title={t("feedback.up")}
        onClick={() => void send("up")}
        className={cn(given === "up" && chosen)}
      >
        <ThumbsUpIcon />
      </Button>
      <Button
        variant="ghost"
        size="icon"
        disabled={disabled}
        aria-pressed={given === "down"}
        aria-expanded={noteOpen}
        aria-label={t("feedback.down")}
        title={t("feedback.down")}
        onClick={() => setNoteOpen(!noteOpen)}
        className={cn(given === "down" && chosen)}
      >
        <ThumbsDownIcon />
      </Button>
    </>
  );
}

export function FeedbackNote({ feedback }: { feedback: Feedback }) {
  const { t } = useI18n();
  const id = useId();
  const [note, setNote] = useState("");
  const [reason, setReason] = useState<UserReason>("");
  const { given, state, noteOpen, setNoteOpen, send } = feedback;

  // Form yazı alanının altında kalmasın: açılınca düğmeleriyle birlikte görünür yere kayar.
  const form = useRef<HTMLFormElement>(null);
  useEffect(() => {
    if (noteOpen) form.current?.scrollIntoView({ block: "nearest" });
  }, [noteOpen]);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    void send("down", note.trim(), reason);
  };

  return (
    <>
      {noteOpen && !given ? (
        <form ref={form} onSubmit={submit} className="space-y-3 rounded-xl border bg-card p-3">
          <fieldset>
            <legend className="mb-1.5 text-[0.9375rem] font-semibold">{t("feedback.why")}</legend>
            <div className="flex flex-wrap gap-2">
              {USER_REASONS.map(([value, label], index) => (
                <label
                  key={value}
                  className="flex min-h-11 cursor-pointer items-center rounded-xl border px-3.5 transition-colors hover:bg-user-bubble has-checked:border-primary has-checked:bg-primary has-checked:text-primary-foreground has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-link"
                >
                  <input
                    type="radio"
                    name={`${id}-neden`}
                    value={value}
                    checked={reason === value}
                    autoFocus={index === 0}
                    onChange={() => setReason(value)}
                    className="sr-only"
                  />
                  {t(label)}
                </label>
              ))}
            </div>
          </fieldset>
          <label htmlFor={id} className="mb-1.5 block text-[0.9375rem] font-semibold">
            {t("feedback.label")}
          </label>
          <textarea
            id={id}
            rows={2}
            maxLength={1000}
            value={note}
            onChange={(event) => setNote(event.target.value)}
            className="w-full resize-y rounded-lg border bg-background px-3 py-2"
          />
          <p className="text-[0.8125rem] text-muted-foreground">{t("feedback.privacy")}</p>
          <div className="flex justify-end gap-2">
            <Button variant="outline" onClick={() => setNoteOpen(false)}>
              {t("feedback.cancel")}
            </Button>
            <Button type="submit" disabled={state === "sending"}>
              {t("feedback.send")}
            </Button>
          </div>
        </form>
      ) : null}
      <p role="status" className="text-sm text-muted-foreground empty:hidden">
        {given ? t("feedback.thanks") : state === "failed" ? t("feedback.failed") : null}
      </p>
    </>
  );
}
