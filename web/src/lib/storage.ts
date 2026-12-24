// localStorage kapalıysa (gizli pencere, kota) uygulama yine çalışsın: okuma null, yazma sessiz geçer.
const PREFIX = "asistan.";

export function readItem(key: string): string | null {
  try {
    return localStorage.getItem(PREFIX + key);
  } catch {
    return null;
  }
}

export function writeItem(key: string, value: string): void {
  try {
    localStorage.setItem(PREFIX + key, value);
  } catch {
    /* saklanamadı; ekrandaki durum geçerli kalır */
  }
}
