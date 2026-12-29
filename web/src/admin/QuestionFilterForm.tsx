import { useCallback } from "react";
import type { QuestionStatus } from "@/admin/api";
import { Field, INPUT, ReviewField, SearchField } from "@/admin/Field";
import type { QuestionFilters } from "@/admin/question-filters";
import { STATUS_LABELS } from "@/admin/status-labels";
import { Select } from "@/components/ui/select";
import { site } from "@/config/site";
import { useI18n } from "@/i18n";

// Bölüm değeri boş metin olabildiği için ("Bölüm seçmeden") "Hepsi" seçeneği ayrı bir değer taşır.
const ANY = "*";

/** onChange yalnızca değişen alanı verir ve her çizimde aynı işlev olmalıdır (arama kutusu onu bekletir). */
export function QuestionFilterForm({ value, onChange }: { value: QuestionFilters; onChange: (patch: Partial<QuestionFilters>) => void }) {
  const { t, pick } = useI18n();
  const search = useCallback((text: string) => onChange({ text }), [onChange]);
  return (
    <div role="group" aria-label={t("admin.filter")} className="grid grid-cols-2 gap-3 md:grid-cols-3">
      <SearchField onChange={search} className="col-span-full" />
      <Field label={t("admin.status")}>
        <Select value={value.status} onChange={(event) => onChange({ status: event.target.value as QuestionFilters["status"] })}>
          <option value="unanswered">{t("admin.unanswered")}</option>
          <option value="all">{t("admin.all")}</option>
          {(Object.keys(STATUS_LABELS) as QuestionStatus[]).map((status) => (
            <option key={status} value={status}>
              {t(STATUS_LABELS[status])}
            </option>
          ))}
        </Select>
      </Field>
      <ReviewField value={value.review} onChange={(review) => onChange({ review })} />
      <Field label={t("program.label")}>
        <Select
          value={value.program ?? ANY}
          onChange={(event) => onChange({ program: event.target.value === ANY ? null : event.target.value })}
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
        <Select value={value.language} onChange={(event) => onChange({ language: event.target.value as QuestionFilters["language"] })}>
          <option value="">{t("admin.all")}</option>
          <option value="tr">Türkçe</option>
          <option value="en">English</option>
        </Select>
      </Field>
      <Field label={t("admin.from")}>
        <input type="date" value={value.from} max={value.to || undefined} onChange={(event) => onChange({ from: event.target.value })} className={INPUT} />
      </Field>
      <Field label={t("admin.to")}>
        <input type="date" value={value.to} min={value.from || undefined} onChange={(event) => onChange({ to: event.target.value })} className={INPUT} />
      </Field>
    </div>
  );
}
