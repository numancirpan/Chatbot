import { useId, useState, type FormEvent } from "react";
import type { Review, Tracking } from "@/admin/api";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";
import { useI18n } from "@/i18n";
import type { StringKey } from "@/i18n/strings";

export const REVIEW_LABELS: Record<Review, StringKey> = {
  yeni: "review.new",
  incelendi: "review.seen",
  duzeltildi: "review.fixed",
};
export const REVIEWS = Object.keys(REVIEW_LABELS) as Review[];

/**
 * Bir kaydın iş takibi: durum seçilince hemen, not "Kaydet" ile kaydedilir. Ekrandaki değer her zaman
 * sunucudan dönen kayıttır; kaydedilemezse eski değer kalır, not da sunucuda maskelenmiş haliyle görünür.
 */
export function ReviewControls({ item, onSave }: { item: Tracking; onSave: (change: Partial<Tracking>) => Promise<void> }) {
  const { t } = useI18n();
  const id = useId();
  const [draft, setDraft] = useState<string | null>(null); // null: not kutusu kapalı
  const [state, setState] = useState<"idle" | "saving" | "failed">("idle");

  const save = async (change: Partial<Tracking>) => {
    setState("saving");
    try {
      await onSave(change);
      setState("idle");
      return true;
    } catch {
      setState("failed");
      return false;
    }
  };
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (await save({ admin_note: draft ?? "" })) setDraft(null);
  };

  return (
    <div className="space-y-2 pt-1">
      {item.admin_note && draft === null ? (
        <p className="border-l-[3px] border-link pl-3 break-words whitespace-pre-wrap">
          <span className="text-muted-foreground">{t("review.note")}: </span>
          {item.admin_note}
        </p>
      ) : null}
      <div className="flex flex-wrap items-center gap-2">
        <div className="w-40">
          <Select
            aria-label={t("review.label")}
            value={item.review}
            disabled={state === "saving"}
            onChange={(event) => void save({ review: event.target.value as Review })}
          >
            {REVIEWS.map((review) => (
              <option key={review} value={review}>
                {t(REVIEW_LABELS[review])}
              </option>
            ))}
          </Select>
        </div>
        {draft === null ? (
          <Button variant="ghost" onClick={() => setDraft(item.admin_note)}>
            {t(item.admin_note ? "review.editNote" : "review.addNote")}
          </Button>
        ) : null}
      </div>
      {draft !== null ? (
        <form onSubmit={(event) => void submit(event)} className="space-y-2">
          <label htmlFor={id} className="block text-sm text-muted-foreground">
            {t("review.note")}
          </label>
          <textarea
            id={id}
            autoFocus
            rows={3}
            maxLength={1000}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            className="w-full rounded-xl border border-muted-foreground/60 bg-card px-3 py-2"
          />
          <div className="flex gap-2">
            <Button type="submit" disabled={state === "saving"}>
              {t("review.save")}
            </Button>
            <Button variant="ghost" onClick={() => setDraft(null)}>
              {t("feedback.cancel")}
            </Button>
          </div>
        </form>
      ) : null}
      {state === "failed" ? (
        <p role="alert" className="text-destructive">
          {t("review.failed")}
        </p>
      ) : null}
    </div>
  );
}
