/** Milisaniyeyi arayüz dilinde bir ondalıklı saniye olarak yazar: 2340 → "2,3". */
export const formatSeconds = (ms: number, language: string) => (ms / 1000).toLocaleString(language, { maximumFractionDigits: 1 });
