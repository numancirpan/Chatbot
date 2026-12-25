import { useCallback, useState } from "react";
import { ApiError } from "@/lib/api";

/**
 * Paneldeki isteklerin ortak hata yolu: 401 oturumu kapatır, diğer hatalar o bölümde "Yeniden dene"
 * gösterir. attempt, yeniden denemede artar; isteği yapan useEffect ona bağlanır.
 */
export function useLoadErrors(onExpired: () => void) {
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const fail = useCallback(
    (error: unknown) => {
      if (error instanceof ApiError && error.status === 401) onExpired();
      else setFailed(true);
    },
    [onExpired],
  );
  const retry = useCallback(() => {
    setFailed(false);
    setAttempt((value) => value + 1);
  }, []);
  return { failed, attempt, fail, retry };
}
