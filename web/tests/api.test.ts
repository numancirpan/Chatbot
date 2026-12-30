import { describe, expect, it, vi } from "vitest";
import { answerKind, copyText, dailyQuotaResetHour, displayText, linkCitations } from "@/lib/answer";
import { ApiError, streamChat } from "@/lib/api";
import { remaining } from "@/lib/question-limit";
import { ANSWER, answerEvents, BUSY, event, limited, mockApi, NO_ANSWER, streamOf } from "./helpers";

const params = { query: "Kaç AKTS?", sessionId: "s1", programScope: "bilgisayar_muhendisligi", language: "tr" as const };
const source = { title: "D.Ü. Yaz Okulu Yönergesi", url: "https://content.duzce.edu.tr/file/1", number: 1, passages: [] };

describe("streamChat", () => {
  it.each([1, 7, 64, 1_000_000])("akış %d baytlık parçalarla gelse de aynı sonucu verir", async (size) => {
    mockApi(() => new Response(streamOf(answerEvents().join(""), size)));
    const tokens: string[] = [];
    const evidence = vi.fn();
    const answer = await streamChat(params, { onToken: (text) => tokens.push(text), onEvidence: evidence });
    expect(answer).toEqual({ text: ANSWER, sources: [source], kind: "answer", suggestions: [], contact: null });
    expect(tokens.join("")).toBe(ANSWER);
    expect(evidence).toHaveBeenCalledWith(["D.Ü. Yaz Okulu Yönergesi"]);
  });

  it("madde, alıntı, öneri ve iletişimi okur", async () => {
    const kaynak = { baslik: "Yönerge", url: "https://a", kaynak_no: 2, dayanaklar: [{ kaynak_no: 2, madde: "7", alinti: "Cümle." }] };
    const iletisim = { birim: "Sekreterlik", telefon: "0380 000 00 00", dahili: null, eposta: null, kaynak: "https://b", kontrol: "2026-12-30" };
    mockApi(() => new Response(streamOf(answerEvents(ANSWER, [kaynak], "yanit", undefined, { oneriler: ["Soru?"], iletisim }).join(""))));
    expect(await streamChat(params)).toMatchObject({
      sources: [{ number: 2, passages: [{ number: 2, article: "7", quote: "Cümle." }] }],
      suggestions: ["Soru?"],
      contact: { unit: "Sekreterlik", phone: "0380 000 00 00", extension: null, email: null, url: "https://b", checked: "2026-12-30" },
    });
  });

  it("isteği mevcut API'nin alanlarıyla gönderir", async () => {
    const calls = mockApi();
    await streamChat({ ...params, language: "en" });
    expect(calls[0]).toMatchObject({
      path: "/chat/stream",
      body: { query: "Kaç AKTS?", session_id: "s1", program_scope: "bilgisayar_muhendisligi", language: "en" },
    });
  });

  it.each([
    ["error olayı", () => new Response(streamOf(event("error", { detail: "iç hata" }))), "server"],
    ["500 yanıtı", () => new Response("{}", { status: 500 }), "server"],
    ["done gelmeden biten akış", () => new Response(streamOf(event("token", "yarım"))), "server"],
    ["ağ hatası", () => Promise.reject(new TypeError("Failed to fetch")), "network"],
  ] as const)("%s → %s", async (_, chat, kind) => {
    mockApi(chat);
    const error = await streamChat(params).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).kind).toBe(kind);
  });
});

describe("soru sınırı", () => {
  it("her soru aynı tarayıcı kimliğini taşır, kimlik tarayıcıda saklanır", async () => {
    const calls = mockApi();
    await streamChat(params);
    await streamChat({ ...params, sessionId: "s2" });
    const [first, second] = calls.map((call) => call.headers.get("X-Tarayici"));
    expect(first).toBeTruthy();
    expect(second).toBe(first);
  });

  it.each([
    ["tarayici", "dakika", "minute"],
    ["tarayici", "gun", "day"],
    ["ag", "gun", "network"],
  ] as const)("%s/%s sınırı %s nedeniyle ve bitiş anıyla döner", async (kapsam, pencere, reason) => {
    mockApi(() => limited(kapsam, pencere, 30));
    const error = (await streamChat(params).catch((caught: unknown) => caught)) as ApiError;
    expect(error.limit?.reason).toBe(reason);
    expect(error.limit!.until - Date.now()).toBeGreaterThan(29_000);
  });

  it("başka bir 429 soru sınırı sayılmaz", async () => {
    mockApi(() => Response.json({ detail: "Cok fazla yanlis deneme" }, { status: 429 }));
    const error = (await streamChat(params).catch((caught: unknown) => caught)) as ApiError;
    expect(error).toMatchObject({ kind: "server", status: 429, limit: undefined });
  });

  it.each([
    [200, "seconds", 1, 0],
    [59_000, "seconds", 59, 0],
    [59_500, "minutes", 1, 0],
    [59 * 60_000 + 1, "hours", 1, 0],
    [200 * 60_000, "hours", 3, 20],
  ])("kalan %d ms → %s %d %d", (ms, unit, n, minutes) => {
    expect(remaining(ms)).toEqual({ unit, n, minutes });
  });
});

describe("cevap metni", () => {
  it.each([
    ["yanit", "answer"],
    ["kaynak_yok", "noSource"],
    ["bolum_gerekli", "clarify"],
    ["kota", "quota"],
    ["kesinti", "busy"],
    ["sohbet", "plain"],
  ])("sunucu %s derse tür %s olur, metne bakılmaz", async (durum, kind) => {
    mockApi(() => new Response(streamOf(answerEvents(BUSY, [], durum).join(""))));
    expect((await streamChat(params)).kind).toBe(kind);
  });

  it("günlük kota ayrı tür olur", async () => {
    mockApi(() => new Response(streamOf(answerEvents(BUSY, [], "kota", "gunluk").join(""))));
    expect((await streamChat(params)).kind).toBe("quotaDaily");
    mockApi(() => new Response(streamOf(answerEvents(BUSY, [], "kota", "dakikalik").join(""))));
    expect((await streamChat(params)).kind).toBe("quota");
  });

  it("günlük kotanın Türkiye saati ABD yaz saatine göre değişir", () => {
    expect(dailyQuotaResetHour(new Date("2026-12-26T09:00:00Z"))).toBe(11);
    expect(dailyQuotaResetHour(new Date("2027-07-01T09:00:00Z"))).toBe(10);
  });

  it("sunucu türü söylemezse sabit metinlerden tanır", () => {
    expect(answerKind(ANSWER, [source])).toBe("answer");
    expect(answerKind(NO_ANSWER, [])).toBe("noSource");
    expect(answerKind(BUSY, [source])).toBe("busy");
    expect(answerKind("Bu bilgi bölüm veya fakülteye göre değişebilmektedir. Lütfen bölüm/program belirterek tekrar sorunuz.", [])).toBe(
      "clarify",
    );
    expect(answerKind("Merhaba, buradayim.", [])).toBe("plain");
  });

  it("İngilizce sabit metinleri de tanır", () => {
    expect(
      answerKind(
        "Dear student,\nI could not find this information in the official documents. Please contact the Student Affairs Office.",
        [],
      ),
    ).toBe("noSource");
    expect(answerKind("The language model that writes answers cannot be reached right now.", [source])).toBe("busy");
    expect(answerKind("Please ask again and mention your department or program.", [])).toBe("clarify");
  });

  it("selamlamayı ve sondaki kaynak yazısını ekranda göstermez", () => {
    expect(displayText(ANSWER)).toBe("En fazla 24 AKTS alabilirsiniz. [Kaynak 1]");
    expect(displayText("Dear student,\nYes. [Kaynak 2]\n\nSources: [Kaynak 2] X")).toBe("Yes. [Kaynak 2]");
  });

  it("kaynak etiketlerini bağlantıya çevirir", () => {
    expect(linkCitations("A [Kaynak 1] B [Kaynak 2, Kaynak 3].")).toBe("A [1](#kaynak-1) B [2](#kaynak-2)[3](#kaynak-3).");
  });

  it("yazı harf harf açılırken yarım etiketi göstermez", () => {
    const text = "Süre 24 AKTS [Kaynak 1]. Ayrıntı [Source 2, Source 3]";
    for (let end = 0; end <= text.length; end++) {
      const shown = linkCitations(text.slice(0, end)).replace(/\[\d+\]\(#kaynak-\d+\)/g, "");
      expect(shown).not.toMatch(/[[\]]/);
    }
    expect(linkCitations("Bkz. [Ek-1")).toBe("Bkz. [Ek-1");
  });

  it("kopyalanan metin kaynak adreslerini taşır", () => {
    expect(copyText(ANSWER, [source])).toBe(`En fazla 24 AKTS alabilirsiniz. [1]\n\n[1] ${source.title}\n${source.url}`);
  });
});
