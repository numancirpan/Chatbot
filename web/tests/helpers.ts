import { vi } from "vitest";

export const SOURCE = {
  kategori: "yaz_okulu",
  baslik: "D.Ü. Yaz Okulu Yönergesi",
  url: "https://content.duzce.edu.tr/file/1",
  kaynak_no: 1,
};
export const ANSWER = "Sayın öğrencimiz,\nEn fazla 24 AKTS alabilirsiniz. [Kaynak 1]\n\nDayanak: [Kaynak 1] D.Ü. Yaz Okulu Yönergesi";
export const NO_ANSWER =
  "Sayın öğrencimiz,\nBu konuda resmi belgelerde bilgiye ulaşılamadım. Lütfen Öğrenci İşleri birimi ile iletişime geçiniz.";
export const BUSY =
  "Sayın öğrencimiz,\nŞu anda cevap üreten dil modeline ulaşılamıyor. Sorunuzla en ilgili resmi kaynaklar aşağıda listelenmiştir.";

export const event = (name: string, data: unknown) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`;

/** extra: done olayına eklenen alanlar (öneriler, iletişim). */
export const answerEvents = (
  cevap = ANSWER,
  kaynaklar: unknown[] = [SOURCE],
  durum?: string,
  kota_turu?: string,
  extra: Record<string, unknown> = {},
) => [
  event("status", "Resmi kaynaklarda aranıyor"),
  event("evidence", ["D.Ü. Yaz Okulu Yönergesi"]),
  event("status", "Cevap yazılıyor"),
  event("token", cevap),
  event("done", { query: "s", cevap, kaynaklar, durum, kota_turu, ...extra }),
];

/** Metni verilen boyda baytlara bölen akış; Türkçe harflerin ortasından da böler. */
export function streamOf(text: string, size = 1_000_000): ReadableStream<Uint8Array> {
  const bytes = new TextEncoder().encode(text);
  let at = 0;
  return new ReadableStream({
    pull(controller) {
      if (at >= bytes.length) return controller.close();
      controller.enqueue(bytes.slice(at, at + size));
      at += size;
    },
  });
}

export interface Call {
  path: string;
  body: Record<string, unknown>;
  headers: Headers;
  signal: AbortSignal | null;
}

/** fetch yerine geçer; /chat/stream için `chat`, diğer uçlar için 200 döner ve çağrıları kaydeder. */
export function mockApi(chat: (call: Call) => Response | Promise<Response> = () => new Response(streamOf(answerEvents().join("")))) {
  const calls: Call[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const call: Call = {
        path: url.replace("/api", ""),
        body: init?.body ? JSON.parse(init.body as string) : {},
        headers: new Headers(init?.headers),
        signal: init?.signal ?? null,
      };
      calls.push(call);
      return call.path === "/chat/stream" ? chat(call) : new Response("{}");
    }),
  );
  return calls;
}

/** Hiç bitmeyen cevap; yalnızca durdurulunca kesilir. */
export function hanging(events: string[]) {
  return ({ signal }: Call) =>
    new Response(
      new ReadableStream({
        start(controller) {
          for (const item of events) controller.enqueue(new TextEncoder().encode(item));
          signal?.addEventListener("abort", () => controller.error(new DOMException("durduruldu", "AbortError")));
        },
      }),
    );
}

/** Soru sınırı dolduğunda sunucunun cevabı (api.py limit_questions). */
export const limited = (kapsam: "tarayici" | "ag", pencere: "dakika" | "gun", bekleme_sn: number) =>
  Response.json({ detail: { kod: "soru_siniri", kapsam, pencere, bekleme_sn } }, { status: 429 });
