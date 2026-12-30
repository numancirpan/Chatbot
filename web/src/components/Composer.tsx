import { ArrowUpIcon, SquareIcon } from "lucide-react";
import { useLayoutEffect, useRef, type FormEvent, type KeyboardEvent } from "react";
import { PrivacyLink } from "@/components/PrivacyLink";
import { QuestionLength } from "@/components/QuestionLength";
import { Button } from "@/components/ui/button";
import { MAX_QUESTION_CHARS } from "@/config/limits";
import { useI18n } from "@/i18n";
import { isTrial } from "@/lib/trial";
import { useMediaQuery } from "@/lib/use-media-query";
import { cn } from "@/lib/utils";

const MOUSE = "(pointer: fine)";

/** Dokunmatikte odaklanmaz: klavye kendiliğinden açılıp ekranın yarısını kapatırdı. */
export function focusComposer() {
  if (window.matchMedia(MOUSE).matches) document.getElementById("soru")?.focus({ preventScroll: true });
}

interface Props {
  value: string;
  onChange: (value: string) => void;
  onSend: () => void;
  onStop: () => void;
  /** Yanıt aranıyor ya da yazılıyor: gönder düğmesi durdura döner. */
  running: boolean;
  first: boolean;
  className?: string;
}

/**
 * Yazı alanı. Enter gönderir, Shift+Enter alt satıra geçer. Soru ekranında ve sohbette aynı kutudur
 * (ChatScreen), böylece ekran değişirken yerinden kayabilir ve odak kaybolmaz.
 */
export function Composer({ value, onChange, onSend, onStop, running, first, className }: Props) {
  const { t } = useI18n();
  const mouse = useMediaQuery(MOUSE);
  const input = useRef<HTMLTextAreaElement>(null);

  // Yazdıkça büyür; altı satırdan sonra kendi içinde kayar (max-h-41).
  useLayoutEffect(() => {
    const element = input.current!;
    element.style.height = "auto";
    element.style.height = `${element.scrollHeight}px`;
  }, [value]);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (running) onStop();
    else onSend();
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === "Escape" && running) onStop();
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return;
    event.preventDefault();
    if (!running) onSend();
  };

  return (
    <form
      onSubmit={submit}
      className={cn("flex flex-wrap items-end gap-x-2 rounded-2xl border-[1.5px] bg-card p-1.5 pl-4 text-foreground focus-within:border-link", className)}
    >
      <textarea
        ref={input}
        id="soru"
        autoFocus={mouse}
        rows={1}
        maxLength={MAX_QUESTION_CHARS}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={onKeyDown}
        aria-label={t("composer.label")}
        placeholder={t(first ? "composer.first" : "composer.next")}
        className="max-h-41 min-h-11 min-w-0 flex-1 resize-none bg-transparent py-2.5 leading-6 outline-none placeholder:text-muted-foreground"
      />
      {/* Sunucu en az iki karakter istiyor. */}
      <Button type="submit" size="icon" disabled={!running && value.trim().length < 2} aria-label={t(running ? "composer.stop" : "composer.send")}>
        {running ? <SquareIcon className="size-4! fill-current" /> : <ArrowUpIcon />}
      </Button>
      <QuestionLength length={value.length} />
    </form>
  );
}

/** Yazı alanının altındaki iki uyarı: yanıtı doğrulama ve soru ve yanıtların kaydedilmesi. */
export function ComposerNote() {
  const { t } = useI18n();
  return (
    <p className="text-center text-[0.8125rem] leading-snug text-balance">
      {t("composer.note")} {t(isTrial() ? "composer.trial" : "composer.recorded")}{" "}
      <PrivacyLink />
    </p>
  );
}
