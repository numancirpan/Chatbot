import { useEffect, useState } from "react";
import type { Page } from "@/admin/api";
import { useLoadErrors } from "@/admin/use-load-errors";
import { ApiError } from "@/lib/api";

/**
 * Yeniden eskiye sayfalanan liste: ilk sayfayı ister, more() eskileri sona ekler.
 * load, süzgeç değişince değişen bir useCallback olmalıdır; değişince liste baştan istenir.
 */
export function usePages<T extends { id: number }>(load: (beforeId: number | null) => Promise<Page<T>>, onExpired: () => void) {
  const { failed, attempt, fail, retry } = useLoadErrors(onExpired);
  const [page, setPage] = useState<Page<T> | null>(null);
  const [loadingMore, setLoadingMore] = useState(false);

  useEffect(() => {
    let current = true; // süzgeç değişirse geç gelen eski liste yazılmaz
    setPage(null);
    load(null).then(
      (value) => current && setPage(value),
      (error: unknown) => current && fail(error),
    );
    return () => void (current = false);
  }, [load, attempt, fail]);

  const more = async () => {
    if (!page?.next_before_id) return;
    setLoadingMore(true);
    try {
      const next = await load(page.next_before_id);
      // Beklerken süzgeç değiştiyse liste artık başka; bu sayfa ona eklenmez.
      setPage((now) => (now === page ? { ...next, items: [...page.items, ...next.items] } : now));
    } catch (error) {
      fail(error);
    } finally {
      setLoadingMore(false);
    }
  };

  /**
   * Değiştirilen kaydı listede yerinde yeniler. Kayıt artık süzgece uymasa da liste yenilenene kadar
   * kalır; yoksa durumunu değiştirdiğiniz satır gözünüzün önünden kaybolurdu.
   */
  const update = async (request: Promise<T>) => {
    try {
      const item = await request;
      setPage((now) => now && { ...now, items: now.items.map((old) => (old.id === item.id ? { ...old, ...item } : old)) });
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) onExpired();
      throw error;
    }
  };
  return { page, update, failed, retry, more, loadingMore };
}
