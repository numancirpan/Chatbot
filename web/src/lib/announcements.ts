import { request } from "@/lib/api";

/** Bölümün ya da fakültesinin sitesindeki bir duyuru. */
export interface Announcement {
  id: string;
  title: string;
  url: string;
  /** Duyuruyu yayımlayan bölüm ya da fakülte. */
  unit: string;
  /** YYYY-AA-GG */
  published: string;
  /** Yayımlandıktan sonra güncellendiyse günü; yoksa null. */
  updated: string | null;
  /** Duyurunun metni. Kişi listesi taşıyan duyuruda boştur, yalnızca bağlantısı gösterilir. */
  text: string;
  attachments: { name: string; url: string }[];
}

export interface AnnouncementPage {
  /** none: bölüm takip edilmiyor. pending: ilk tarama henüz gelmedi. stale: son tarama gecikti. */
  status: "current" | "stale" | "pending" | "none";
  /** Son taramanın zamanı (ISO); hiç taranmadıysa null. */
  checkedAt: string | null;
  /** Duyuruların alındığı resmî sayfalar. */
  pages: { name: string; url: string }[];
  items: Announcement[];
}

const STATUS = { guncel: "current", eski: "stale", bekliyor: "pending", yok: "none" } as const;

interface RawPage {
  durum: keyof typeof STATUS;
  son_tarama: string | null;
  sayfalar: { ad: string; adres: string }[];
  duyurular: {
    kimlik: string;
    baslik: string;
    adres: string;
    birim: string;
    yayin: string;
    guncelleme: string | null;
    metin: string;
    ekler: { ad: string; adres: string }[];
  }[];
}

/** Seçili bölümün duyuruları (GET /announcements). */
export async function fetchAnnouncements(program: string, signal: AbortSignal): Promise<AnnouncementPage> {
  const response = await request(`/announcements?program=${encodeURIComponent(program)}`, { signal });
  const raw = (await response.json()) as RawPage;
  return {
    status: STATUS[raw.durum],
    checkedAt: raw.son_tarama,
    pages: raw.sayfalar.map(({ ad, adres }) => ({ name: ad, url: adres })),
    items: raw.duyurular.map((item) => ({
      id: item.kimlik,
      title: item.baslik,
      url: item.adres,
      unit: item.birim,
      published: item.yayin,
      updated: item.guncelleme,
      text: item.metin,
      attachments: item.ekler.map(({ ad, adres }) => ({ name: ad, url: adres })),
    })),
  };
}

const DAY = 86_400_000;
const NEW_DAYS = 3;

/** Son üç günde yayımlandı ya da güncellendi mi? */
export function isRecent(item: Announcement, now = Date.now()): boolean {
  return now - Date.parse(`${item.updated ?? item.published}T00:00:00+03:00`) < NEW_DAYS * DAY;
}
