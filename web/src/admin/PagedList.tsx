import type { ReactNode } from "react";
import { Failed, Loading } from "@/admin/LoadState";
import type { usePages } from "@/admin/use-pages";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/i18n";
import type { StringKey } from "@/i18n/strings";

/** usePages sonucunun görünümü: yükleniyor, hata, boş liste, kayıtlar ve "Daha eskileri göster". */
export function PagedList<T extends { id: number }>({
  pages: { page, failed, retry, more, loadingMore },
  empty,
  children,
}: {
  pages: ReturnType<typeof usePages<T>>;
  empty: StringKey;
  children: (item: T) => ReactNode;
}) {
  const { t } = useI18n();
  if (failed) return <Failed onRetry={retry} />;
  if (!page) return <Loading />;
  if (!page.items.length) return <p className="py-4 text-muted-foreground">{t(empty)}</p>;
  return (
    <>
      <ul className="mt-2 divide-y">
        {page.items.map((item) => (
          <li key={item.id} className="space-y-2 py-4">
            {children(item)}
          </li>
        ))}
      </ul>
      {page.next_before_id ? (
        <Button variant="outline" disabled={loadingMore} onClick={() => void more()}>
          {t("admin.more")}
        </Button>
      ) : null}
    </>
  );
}
