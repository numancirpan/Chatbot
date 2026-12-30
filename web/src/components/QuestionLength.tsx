import { MAX_QUESTION_CHARS } from "@/config/limits";
import { useI18n } from "@/i18n";

/** Soru sınıra yaklaşınca çıkan sayaç. Yazı alanı sınırdan sonrasını almaz; nedeni burada yazar. */
export function QuestionLength({ length }: { length: number }) {
  const { t } = useI18n();
  const full = length >= MAX_QUESTION_CHARS;
  return (
    <p className="basis-full pr-2 text-right text-sm text-muted-foreground empty:hidden" role="status">
      {/* Her harfte değil, yalnız sınıra varınca duyurulur. */}
      {full ? t("composer.full", { max: MAX_QUESTION_CHARS }) : null}
      {!full && length >= MAX_QUESTION_CHARS * 0.9 ? (
        <span aria-hidden>{t("composer.length", { n: length, max: MAX_QUESTION_CHARS })}</span>
      ) : null}
    </p>
  );
}
