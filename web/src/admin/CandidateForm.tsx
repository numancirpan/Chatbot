import { useState, type FormEvent } from "react";
import { addCandidate, type Group } from "@/admin/api";
import { Field, INPUT } from "@/admin/Field";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/i18n";
import type { StringKey } from "@/i18n/strings";
import { ApiError } from "@/lib/api";

const AREA = "w-full rounded-xl border border-muted-foreground/60 bg-card px-3 py-2";

function errorText(error: unknown): StringKey {
  if (error instanceof ApiError && error.status === 400) return "candidate.personal";
  if (error instanceof ApiError && error.status === 409) return "candidate.duplicate";
  return "review.failed";
}

/**
 * Gruptan test adayı: yönetici soruyu düzenler, beklenen cevabı ve kaynağı yazar, kişisel bilgi
 * olmadığını onaylar. Onay kutusu bilerek boş gelir; numara ve e-postayı sunucu ayrıca denetler.
 */
export function CandidateForm({
  group,
  onAdded,
  onCancel,
  onExpired,
}: {
  group: Group;
  onAdded: () => void;
  onCancel: () => void;
  onExpired: () => void;
}) {
  const { t } = useI18n();
  // Bölüm yalnızca soru kaydında var; geri bildirimde tutulmuyor.
  const asked = group.records.find((record) => record.kind === "question");
  const [query, setQuery] = useState(group.query);
  const [answer, setAnswer] = useState("");
  const [url, setUrl] = useState("");
  const [clean, setClean] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<StringKey | null>(null);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await addCandidate({
        query: query.trim(),
        expected_answer: answer.trim(),
        source_url: url.trim(),
        program: asked?.program ?? "",
        language: group.records[0]?.language === "en" ? "en" : "tr",
        reason: group.reason,
        no_personal_data: clean,
      });
      onAdded();
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 401) onExpired();
      else {
        setError(errorText(cause));
        setBusy(false);
      }
    }
  };

  return (
    <form onSubmit={(event) => void submit(event)} className="space-y-3 rounded-xl border bg-card p-4">
      <Field label={t("candidate.query")}>
        <textarea required minLength={2} maxLength={2000} rows={2} value={query} onChange={(event) => setQuery(event.target.value)} className={AREA} />
      </Field>
      <Field label={t("candidate.answer")}>
        <textarea required minLength={2} maxLength={4000} rows={3} value={answer} onChange={(event) => setAnswer(event.target.value)} className={AREA} />
      </Field>
      <Field label={t("candidate.source")}>
        <input type="url" pattern="https?://.+" maxLength={500} value={url} onChange={(event) => setUrl(event.target.value)} className={INPUT} />
      </Field>
      <label className="flex min-h-11 cursor-pointer items-center gap-3">
        <input type="checkbox" required checked={clean} onChange={(event) => setClean(event.target.checked)} className="size-5 shrink-0 accent-link" />
        {t("candidate.confirm")}
      </label>
      {error ? (
        <p role="alert" className="text-destructive">
          {t(error)}
        </p>
      ) : null}
      <div className="flex gap-2">
        <Button type="submit" disabled={busy || !clean}>
          {t("candidate.save")}
        </Button>
        <Button variant="ghost" onClick={onCancel}>
          {t("feedback.cancel")}
        </Button>
      </div>
    </form>
  );
}
