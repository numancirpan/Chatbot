import { AuiIf, ComposerPrimitive, useAuiState } from "@assistant-ui/react";
import { ArrowUpIcon, SquareIcon } from "lucide-react";
import { QuestionLength } from "@/components/QuestionLength";
import { buttonVariants } from "@/components/ui/button";
import { MAX_QUESTION_CHARS } from "@/config/limits";
import { useI18n } from "@/i18n";
import { isTrial } from "@/lib/trial";
import { useMediaQuery } from "@/lib/use-media-query";
import { cn } from "@/lib/utils";

/** Yazı alanı. Enter gönderir, Shift+Enter alt satıra geçer; cevap yazılırken gönder düğmesi durdura döner. */
export function Composer({ first = false, className }: { first?: boolean; className?: string }) {
  const { t } = useI18n();
  // Dokunmatikte kendiliğinden odaklanmak klavyeyi açıp ekranın yarısını kapatır.
  const mouse = useMediaQuery("(pointer: fine)");
  const length = useAuiState((state) => state.composer.text.length);
  return (
    <ComposerPrimitive.Root
      className={cn("flex flex-wrap items-end gap-x-2 rounded-2xl border-[1.5px] bg-card p-1.5 pl-4 focus-within:border-link", className)}
    >
      <ComposerPrimitive.Input
        id="soru"
        autoFocus={mouse}
        rows={1}
        maxRows={6}
        maxLength={MAX_QUESTION_CHARS}
        aria-label={t("composer.label")}
        placeholder={t(first ? "composer.first" : "composer.next")}
        className="min-h-11 min-w-0 flex-1 resize-none bg-transparent py-2.5 leading-6 outline-none placeholder:text-muted-foreground"
      />
      <AuiIf condition={(state) => !state.thread.isRunning}>
        <ComposerPrimitive.Send aria-label={t("composer.send")} className={buttonVariants({ size: "icon" })}>
          <ArrowUpIcon />
        </ComposerPrimitive.Send>
      </AuiIf>
      <AuiIf condition={(state) => state.thread.isRunning}>
        <ComposerPrimitive.Cancel aria-label={t("composer.stop")} className={buttonVariants({ size: "icon" })}>
          <SquareIcon className="size-4! fill-current" />
        </ComposerPrimitive.Cancel>
      </AuiIf>
      <QuestionLength length={length} />
    </ComposerPrimitive.Root>
  );
}

/** Yazı alanının altındaki iki uyarı: yanıtı doğrulama ve soru ve yanıtların kaydedilmesi. */
export function ComposerNote() {
  const { t } = useI18n();
  return (
    <p className="text-center text-[0.8125rem] leading-snug text-balance text-muted-foreground">
      {t("composer.note")} {t(isTrial() ? "composer.trial" : "composer.recorded")}
    </p>
  );
}
