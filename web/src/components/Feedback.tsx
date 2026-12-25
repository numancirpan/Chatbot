import { ThumbsDownIcon, ThumbsUpIcon } from "lucide-react";
import { useId, useState, type FormEvent } from "react";
import { useChat } from "@/chat/ChatProvider";
import type { AssistantMessage } from "@/chat/store";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/i18n";
import { cn } from "@/lib/utils";

/**
 * Beğeni durumu. Beğendim hemen gider; beğenmedim önce isteğe bağlı bir not sorar.
 * Gönderilen oy değiştirilemez: API'de değiştirme ucu yok, ikinci basış yeni kayıt açardı.
 */
export function useFeedback(message: AssistantMessage) {
  const { store } = useChat();
  const [noteOpen, setNoteOpen] = useState(false);
  const [state, setState] = useState<"idle" | "sending" | "failed">("idle");

  const send = async (rating: "up" | "down", note = "") => {
    setState("sending");
    try {
      await store.rate(message.id, rating, note);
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
  const { given, state, noteOpen, setNoteOpen, send } = feedback;

  const submit = (event: FormEvent) => {
    event.preventDefault();
    void send("down", note.trim());
  };

  return (
    <>
      {noteOpen && !given ? (
        <form onSubmit={submit} className="space-y-2 rounded-xl border bg-card p-3">
          <label htmlFor={id} className="block text-[0.9375rem] font-semibold">
            {t("feedback.label")}
          </label>
          <textarea
            id={id}
            autoFocus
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
