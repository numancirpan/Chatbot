import { useCallback, useState } from "react";
import { getFeedback, getFeedbackCsv, trackFeedback, type FeedbackQuery, type Rating } from "@/admin/api";
import { csvName, DownloadButton } from "@/admin/DownloadButton";
import { FeedbackItem } from "@/admin/FeedbackItem";
import { Field, ReviewField, SearchField } from "@/admin/Field";
import { PagedList } from "@/admin/PagedList";
import { ReviewControls } from "@/admin/ReviewControls";
import { usePages } from "@/admin/use-pages";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";
import { useI18n } from "@/i18n";
import type { StringKey } from "@/i18n/strings";
import type { UserReason } from "@/lib/api";
import { USER_REASONS } from "@/lib/user-reasons";

const FILTERS: [Rating, StringKey][] = [
  [null, "admin.all"],
  ["down", "admin.down"],
  ["up", "admin.up"],
];

/** Geri bildirimler sekmesi: süzgeç ve yeniden eskiye liste. Sekme her açıldığında güncel liste istenir. */
export function FeedbackList({ onExpired }: { onExpired: () => void }) {
  const { t } = useI18n();
  const [query, setQuery] = useState<FeedbackQuery>({ rating: null, user_reason: "", review: null, q: "" });
  const load = useCallback((beforeId: number | null) => getFeedback(query, beforeId), [query]);
  const pages = usePages(load, onExpired);
  const search = useCallback((q: string) => setQuery((now) => ({ ...now, q })), []);

  return (
    <>
      <div className="grid gap-3 sm:grid-cols-[2fr_1fr_1fr]">
        <SearchField onChange={search} />
        <Field label={t("admin.userReason")}>
          <Select value={query.user_reason} onChange={(event) => setQuery({ ...query, user_reason: event.target.value as UserReason })}>
            <option value="">{t("admin.all")}</option>
            {USER_REASONS.map(([value, label]) => (
              <option key={value} value={value}>
                {t(label)}
              </option>
            ))}
          </Select>
        </Field>
        <ReviewField value={query.review} onChange={(review) => setQuery({ ...query, review })} />
      </div>
      <div role="group" aria-label={t("admin.filter")} className="mt-3 flex flex-wrap gap-2">
        {FILTERS.map(([value, label]) => (
          <Button
            key={label}
            variant={query.rating === value ? "default" : "outline"}
            aria-pressed={query.rating === value}
            onClick={() => setQuery({ ...query, rating: value })}
          >
            {t(label)}
          </Button>
        ))}
      </div>
      <DownloadButton label="admin.csv" filename={csvName("geri-bildirimler")} load={() => getFeedbackCsv(query)} onExpired={onExpired} />
      <PagedList pages={pages} empty="admin.empty">
        {(item) => (
          <>
            <FeedbackItem item={item} />
            <ReviewControls item={item} onSave={(change) => pages.update(trackFeedback(item.id, change))} />
          </>
        )}
      </PagedList>
    </>
  );
}
