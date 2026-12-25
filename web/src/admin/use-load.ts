import { useEffect, useState } from "react";
import { useLoadErrors } from "@/admin/use-load-errors";

/** Sayfalanmayan veriyi ister. load her çizimde aynı işlev olmalıdır; refresh() ekrandakini silmeden yeniler. */
export function useLoad<T>(load: () => Promise<T>, onExpired: () => void) {
  const { failed, attempt, fail, retry } = useLoadErrors(onExpired);
  const [data, setData] = useState<T | null>(null);
  useEffect(() => {
    let current = true;
    load().then(
      (value) => current && setData(value),
      (error: unknown) => current && fail(error),
    );
    return () => void (current = false);
  }, [load, attempt, fail]);
  return { data, failed, refresh: retry };
}
