import type { ReactNode } from "react";
import type { QuestionStatus } from "@/admin/api";
import type { QuestionFilters } from "@/admin/question-filters";
import { STATUS_LABELS } from "@/admin/QuestionItem";
import { Select } from "@/components/ui/select";
import { site } from "@/config/site";
import { useI18n } from "@/i18n";
import { cn } from "@/lib/utils";

function Field({ label, className, children }: { label: string; className?: string; children: ReactNode }) {
  return (
    <label className={cn("block min-w-0 space-y-1", className)}>
      <span className="block text-sm text-muted-foreground">{label}</span>
      {children}
    </label>
  );
}

// Bölüm değeri boş metin olabildiği için ("Bölüm seçmeden") "Hepsi" seçeneği ayrı bir değer taşır.
const ANY = "*";
const DATE = "h-11 w-full min-w-0 appearance-none rounded-xl border border-muted-foreground/60 bg-card px-3";

export function QuestionFilterForm({ value, onChange }: { value: QuestionFilters; onChange: (value: QuestionFilters) => void }) {
  const { t, pick } = useI18n();
  const set = (patch: Partial<QuestionFilters>) => onChange({ ...value, ...patch });
  return (
    <div role="group" aria-label={t("admin.filter")} className="grid grid-cols-2 gap-3 md:grid-cols-5">
      <Field label={t("admin.status")} className="max-md:col-span-2">
        <Select value={value.status} onChange={(event) => set({ status: event.target.value as QuestionFilters["status"] })}>
          <option value="unanswered">{t("admin.unanswered")}</option>
          <option value="all">{t("admin.all")}</option>
          {(Object.keys(STATUS_LABELS) as QuestionStatus[]).map((status) => (
            <option key={status} value={status}>
              {t(STATUS_LABELS[status])}
            </option>
          ))}
        </Select>
      </Field>
      <Field label={t("program.label")}>
        <Select
          value={value.program ?? ANY}
          onChange={(event) => set({ program: event.target.value === ANY ? null : event.target.value })}
        >
          <option value={ANY}>{t("admin.all")}</option>
          {site.programs.map((program) => (
            <option key={program.value} value={program.value}>
              {pick(program.label)}
            </option>
          ))}
        </Select>
      </Field>
      <Field label={t("admin.language")}>
        <Select value={value.language} onChange={(event) => set({ language: event.target.value as QuestionFilters["language"] })}>
          <option value="">{t("admin.all")}</option>
          <option value="tr">Türkçe</option>
          <option value="en">English</option>
        </Select>
      </Field>
      <Field label={t("admin.from")}>
        <input type="date" value={value.from} max={value.to || undefined} onChange={(event) => set({ from: event.target.value })} className={DATE} />
      </Field>
      <Field label={t("admin.to")}>
        <input type="date" value={value.to} min={value.from || undefined} onChange={(event) => set({ to: event.target.value })} className={DATE} />
      </Field>
    </div>
  );
}
