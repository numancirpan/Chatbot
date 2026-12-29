import { useState } from "react";
import type { QuestionItem } from "@/admin/api";
import { useI18n } from "@/i18n";
import { displayText } from "@/lib/answer";
import { cn } from "@/lib/utils";

// Bundan uzun yanıt dört satırda kesilir; liste taranırken bir yanıt bütün ekranı kaplamasın.
const LONG_CHARS = 280;
const LONG_LINES = 4;

/** Öğrencinin gördüğü yanıt. Uzunsa kısaltılmış gelir, düğmeyle açılır; yoksa nedenini söyler. */
export function AnswerText({ item }: { item: Pick<QuestionItem, "answer" | "status"> }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const text = displayText(item.answer);
  if (!text) {
    return (
      <p className="text-sm text-muted-foreground">{t(item.status === "hata" ? "admin.answerFailed" : "admin.answerMissing")}</p>
    );
  }
  const long = text.length > LONG_CHARS || text.split("\n").length > LONG_LINES;
  return (
    <div>
      <p className={cn("break-words whitespace-pre-wrap", long && !open && "line-clamp-4")}>
        <span className="text-muted-foreground">{t("admin.answer")}: </span>
        {text}
      </p>
      {long ? (
        <button type="button" className="flex min-h-11 items-center text-link underline underline-offset-4" aria-expanded={open} onClick={() => setOpen(!open)}>
          {t(open ? "admin.shortAnswer" : "admin.fullAnswer")}
        </button>
      ) : null}
    </div>
  );
}
