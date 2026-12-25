import { useEffect, useState } from "react";
import { getFeedback, type FeedbackPage, type Rating } from "@/admin/api";
import { FeedbackItem } from "@/admin/FeedbackItem";
import { Failed, Loading } from "@/admin/LoadState";
import { useLoadErrors } from "@/admin/use-load-errors";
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
  const { failed, attempt, fail, retry } = useLoadErrors(onExpired);
  const [rating, setRating] = useState<Rating>(null);
  const [page, setPage] = useState<FeedbackPage | null>(null);
  const [loadingMore, setLoadingMore] = useState(false);

  useEffect(() => {
    let current = true; // süzgeç değişirse geç gelen eski liste yazılmaz
    setPage(null);
    getFeedback(rating).then(
      (value) => current && setPage(value),
      (error: unknown) => current && fail(error),
    );
    return () => void (current = false);
  }, [rating, attempt, fail]);

  const more = async () => {
    if (!page?.next_before_id) return;
    setLoadingMore(true);
    try {
      const next = await getFeedback(rating, page.next_before_id);
      // Beklerken süzgeç değiştiyse liste artık başka; bu sayfa ona eklenmez.
      setPage((now) => (now === page ? { ...next, items: [...page.items, ...next.items] } : now));
    } catch (error) {
      fail(error);
    } finally {
      setLoadingMore(false);
    }
  };

  if (failed) return <Failed onRetry={retry} />;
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
      {!page ? <Loading /> : page.items.length === 0 ? <p className="py-4 text-muted-foreground">{t("admin.empty")}</p> : null}
      {page?.items.length ? (
        <ul className="mt-2 divide-y">
          {page.items.map((item) => (
            <FeedbackItem key={item.id} item={item} />
          ))}
        </ul>
      ) : null}
      {page?.next_before_id ? (
        <Button variant="outline" disabled={loadingMore} onClick={() => void more()}>
          {t("admin.more")}
        </Button>
      ) : null}
    </>
  );
}
