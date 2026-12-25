import { useEffect, useRef, useState, type ReactNode } from "react";
import type { Review } from "@/admin/api";
import { REVIEW_LABELS, REVIEWS } from "@/admin/ReviewControls";
import { Select } from "@/components/ui/select";
import { useI18n } from "@/i18n";
import { cn } from "@/lib/utils";

/** Üstünde adı yazan süzgeç alanı. */
export function Field({ label, className, children }: { label: string; className?: string; children: ReactNode }) {
  return (
    <label className={cn("block min-w-0 space-y-1", className)}>
      <span className="block text-sm text-muted-foreground">{label}</span>
      {children}
    </label>
  );
}

export const INPUT = "h-11 w-full min-w-0 appearance-none rounded-xl border border-muted-foreground/60 bg-card px-3";

/** Metin araması. Her harfte istek gitmesin diye yazmayı bırakınca (300 ms) haber verir. */
export function SearchField({ onChange, className }: { onChange: (text: string) => void; className?: string }) {
  const { t } = useI18n();
  const [text, setText] = useState("");
  const sent = useRef("");
  useEffect(() => {
    const next = text.trim();
    if (next === sent.current) return;
    const timer = setTimeout(() => {
      sent.current = next;
      onChange(next);
    }, 300);
    return () => clearTimeout(timer);
  }, [text, onChange]);
  return (
    <Field label={t("admin.search")} className={className}>
      <input type="search" maxLength={200} value={text} onChange={(event) => setText(event.target.value)} className={INPUT} />
    </Field>
  );
}

/** null: bütün iş durumları. */
export function ReviewField({ value, onChange }: { value: Review | null; onChange: (value: Review | null) => void }) {
  const { t } = useI18n();
  return (
    <Field label={t("review.label")}>
      <Select value={value ?? ""} onChange={(event) => onChange((event.target.value || null) as Review | null)}>
        <option value="">{t("admin.all")}</option>
        {REVIEWS.map((review) => (
          <option key={review} value={review}>
            {t(REVIEW_LABELS[review])}
          </option>
        ))}
      </Select>
    </Field>
  );
}
