import { useCallback, useState } from "react";
import { getFeedback, type Rating } from "@/admin/api";
import { FeedbackItem } from "@/admin/FeedbackItem";
import { PagedList } from "@/admin/PagedList";
import { usePages } from "@/admin/use-pages";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/i18n";
import type { StringKey } from "@/i18n/strings";

const FILTERS: [Rating, StringKey][] = [
  [null, "admin.all"],
  ["down", "admin.down"],
  ["up", "admin.up"],
];

/** Geri bildirimler sekmesi: süzgeç ve yeniden eskiye liste. Sekme her açıldığında güncel liste istenir. */
export function FeedbackList({ onExpired }: { onExpired: () => void }) {
  const { t } = useI18n();
  const [rating, setRating] = useState<Rating>(null);
  const load = useCallback((beforeId: number | null) => getFeedback(rating, beforeId), [rating]);
  const pages = usePages(load, onExpired);

  return (
    <>
      <div role="group" aria-label={t("admin.filter")} className="flex flex-wrap gap-2">
        {FILTERS.map(([value, label]) => (
          <Button
            key={label}
            variant={rating === value ? "default" : "outline"}
            aria-pressed={rating === value}
            onClick={() => setRating(value)}
          >
            {t(label)}
          </Button>
        ))}
      </div>
      <PagedList pages={pages} empty="admin.empty">
        {(item) => <FeedbackItem item={item} />}
      </PagedList>
    </>
  );
}
