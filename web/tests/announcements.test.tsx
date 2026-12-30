import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "@/App";
import { I18nProvider } from "@/i18n";
import { isRecent } from "@/lib/announcements";
import { ThemeProvider } from "@/lib/theme";

const PAGES = [
  { ad: "Bilgisayar Mühendisliği", adres: "https://bm.mf.duzce.edu.tr/duyurular" },
  { ad: "Mühendislik Fakültesi", adres: "https://mf.duzce.edu.tr/duyurular" },
];
const item = (id: number, extra = {}) => ({
  kimlik: `bm/${id}`,
  baslik: `Duyuru ${id}`,
  adres: `https://bm.mf.duzce.edu.tr/duyuru/${id}/x`,
  birim: "Bilgisayar Mühendisliği",
  yayin: "2026-12-22",
  guncelleme: null,
  metin: "Kimlik kartı zorunludur.",
  ekler: [],
  ...extra,
});
const page = (duyurular: unknown[] = [], extra = {}) => ({
  durum: "guncel",
  son_tarama: "2026-12-30T03:20:00+00:00",
  sayfalar: PAGES,
  duyurular,
  ...extra,
});

/** /announcements için sırayla verilen cevaplar (sonuncusu tekrar eder); istenen bölümleri döndürür. */
function mockNews(...answers: (object | "kopuk")[]) {
  const programs: string[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      if (!url.startsWith("/api/announcements")) return new Response("{}");
      programs.push(new URL(url, "http://x").searchParams.get("program")!);
      const answer = answers.length > 1 ? answers.shift()! : answers[0]!;
      if (answer === "kopuk") throw new TypeError("ağ yok");
      return Response.json(answer);
    }),
  );
  return programs;
}

const open = async () => {
  render(
    <ThemeProvider>
      <I18nProvider>
        <App />
      </I18nProvider>
    </ThemeProvider>,
  );
  await userEvent.click(screen.getByRole("tab", { name: "Duyurular" }));
};

describe("duyurular sekmesi", () => {
  it("seçili bölümün duyurularını tarihi, güncellemesi ve bağlantılarıyla gösterir", async () => {
    const programs = mockNews(
      page([
        item(1, { guncelleme: "2026-12-29", ekler: [{ ad: "(TIKLAYINIZ)", adres: "https://content.duzce.edu.tr/file/1" }, { ad: "Sınav Kuralları için tıklayınız.", adres: "https://mf.duzce.edu.tr/sayfa/1" }] }),
        item(2, { birim: "Mühendislik Fakültesi" }),
      ]),
    );
    await open();
    const link = await screen.findByRole("link", { name: /Duyuru 1/ });
    expect(link).toHaveAttribute("href", "https://bm.mf.duzce.edu.tr/duyuru/1/x");
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
    const [first, second] = screen.getAllByRole("heading", { level: 3 }).map((heading) => heading.closest("li")!);
    expect(within(first!).getByText("22 Aralık 2026")).toBeInTheDocument();
    expect(within(first!).getByText("29 Aralık 2026 tarihinde güncellendi")).toBeInTheDocument();
    expect(within(first!).getByRole("link", { name: /Duyurudaki dosya ya da bağlantı/ })).toHaveAttribute("href", "https://content.duzce.edu.tr/file/1");
    expect(within(first!).getByRole("link", { name: /^Sınav Kuralları ?\(yeni sekmede açılır\)$/ })).toBeInTheDocument();
    expect(within(first!).queryByText("Bilgisayar Mühendisliği")).not.toBeInTheDocument();
    expect(within(second!).getByText("Mühendislik Fakültesi")).toBeInTheDocument();
    expect(screen.getByText(/Son kontrol: 30 Aralık/)).toHaveTextContent("06:20");
    expect(programs).toEqual(["bilgisayar_muhendisligi"]);
  });

  it("bölüm değişince o bölümünküler gelir", async () => {
    const programs = mockNews(page([item(1)]), page([item(7)]));
    await open();
    await screen.findByRole("link", { name: /Duyuru 1/ });
    await userEvent.selectOptions(screen.getByLabelText("Bölüm"), "Makine Mühendisliği");
    expect(await screen.findByRole("link", { name: /Duyuru 7/ })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Makine Mühendisliği duyuruları" })).toBeInTheDocument();
    expect(programs).toEqual(["bilgisayar_muhendisligi", "makine_muhendisligi"]);
  });

  it("uzun liste onar onar açılır", async () => {
    mockNews(page(Array.from({ length: 13 }, (_, index) => item(index))));
    await open();
    await screen.findByRole("link", { name: /Duyuru 0/ });
    expect(screen.getAllByRole("heading", { level: 3 })).toHaveLength(10);
    await userEvent.click(screen.getByRole("button", { name: "Daha eskileri göster (3)" }));
    expect(screen.getAllByRole("heading", { level: 3 })).toHaveLength(13);
  });

  it("sunucuya ulaşılamazsa söyler, yeniden denenince yükler", async () => {
    mockNews("kopuk", page([item(1)]));
    await open();
    expect(await screen.findByText("Duyurular yüklenemedi")).toBeInTheDocument();
    await userEvent.click(within(screen.getByText("Duyurular yüklenemedi").closest<HTMLElement>("[role=alert]")!).getByRole("button", { name: "Tekrar dene" }));
    expect(await screen.findByRole("link", { name: /Duyuru 1/ })).toBeInTheDocument();
  });

  it("tarama geciktiyse duyurularla birlikte uyarır", async () => {
    mockNews(page([item(1)], { durum: "eski", son_tarama: "2026-12-28T03:20:00+00:00" }));
    await open();
    expect(await screen.findByText(/28 Aralık .* tarihinden beri yenilenemedi/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Duyuru 1/ })).toBeInTheDocument();
  });

  it.each([
    [page([], { durum: "bekliyor", son_tarama: null }), "Duyurular henüz alınmadı", true],
    [page([]), "Yeni duyuru yok", true],
    [page([], { durum: "yok", son_tarama: null, sayfalar: [] }), "Bu bölümün duyuruları henüz burada yok", false],
  ])("boş hâl: %#", async (answer, title, hasLink) => {
    mockNews(answer);
    await open();
    expect(await screen.findByText(title)).toBeInTheDocument();
    expect(screen.queryAllByRole("link", { name: /Bilgisayar Mühendisliği duyuru sayfası/ })).toHaveLength(hasLink ? 1 : 0);
  });

  it("sekme değişince yazılmakta olan soru durur; ok tuşuyla geçilir", async () => {
    mockNews(page([item(1)]));
    await open();
    await userEvent.click(screen.getByRole("tab", { name: "Soru sor" }));
    await userEvent.type(screen.getByLabelText("Sorunuz"), "Staj kaç");
    await userEvent.click(screen.getByRole("tab", { name: "Soru sor" }));
    await userEvent.keyboard("{ArrowRight}");
    expect(screen.getByRole("tab", { name: "Duyurular" })).toHaveFocus();
    expect(await screen.findByRole("link", { name: /Duyuru 1/ })).toBeInTheDocument();
    expect(screen.getByLabelText("Sorunuz")).not.toBeVisible();
    await userEvent.keyboard("{ArrowLeft}");
    expect(screen.getByLabelText("Sorunuz")).toHaveValue("Staj kaç");
    expect(screen.getByLabelText("Sorunuz")).toBeVisible();
  });

  it("yan panelden yeni sohbet açınca soru sekmesine döner", async () => {
    mockNews(page([item(1)]));
    await open();
    await screen.findByRole("link", { name: /Duyuru 1/ });
    await userEvent.click(screen.getByRole("button", { name: "Yeni sohbet" }));
    expect(screen.getByRole("tab", { name: "Soru sor" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByLabelText("Sorunuz")).toHaveFocus();
  });
});

it("yeni etiketi yayından ya da güncellemeden sonra üç gün durur", () => {
  const news = { published: "2026-12-22", updated: "2026-12-28" } as Parameters<typeof isRecent>[0];
  expect(isRecent(news, Date.parse("2026-12-30T12:00:00+03:00"))).toBe(true);
  expect(isRecent(news, Date.parse("2026-12-31T12:00:00+03:00"))).toBe(false);
  expect(isRecent({ ...news, updated: null }, Date.parse("2026-12-30T12:00:00+03:00"))).toBe(false);
});
