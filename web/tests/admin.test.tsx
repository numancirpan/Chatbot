import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { I18nProvider } from "@/i18n";

const TODAY = new Date().toISOString().slice(0, 10);
const STATS = {
  feedback: { total: 3, up: 1, down: 2, daily: [{ day: TODAY, up: 1, down: 1 }] },
  questions: { days: 30, by_status: { yanit: 3, kaynak_yok: 1, kota: 4, sohbet: 9 }, answered: 3, unanswered: 1, answer_rate: 0.75, first_token_p90_ms: 4210 },
  data: { documents: 330, chunks: 3132, last_crawled: "2026-12-24" },
  model: "gemini-test",
};
const item = (id: number, rating: "up" | "down") => ({
  id,
  created_at: "2026-12-24T18:00:00+00:00",
  rating,
  user_reason: rating === "down" ? "eski" : "",
  query: `soru ${id}`,
  answer: "Sayın öğrencimiz,\nCevap metni.",
  note: rating === "down" ? "Tarih eksik" : "",
  sources: ["https://content.duzce.edu.tr/file/1", "javascript:alert(1)"],
  language: "tr",
  model: "gemini-test",
  review: "yeni",
  admin_note: "",
});

const question = (id: number, status: string, extra = {}) => ({
  id,
  created_at: "2026-12-24T18:00:00+00:00",
  query: `kayıtlı soru ${id}`,
  status,
  answer: `kayıtlı yanıt ${id}`,
  conversation: "",
  conversation_size: 1,
  program: "isletme",
  language: "tr",
  duration_ms: 2340,
  first_token_ms: id % 2 ? null : 1480,
  sources: ["https://content.duzce.edu.tr/file/1", "javascript:alert(1)"],
  review: "yeni",
  admin_note: "",
  ...extra,
});

const FOLLOW_UP = { conversation: "ozet-1", conversation_size: 2 };
const LONG_ANSWER = `Sayın öğrencimiz,\n${"Genel not ortalaması aranır. ".repeat(20)}`;

/** Küçük bir sunucu: şifre "dogru-sifre-12", jeton "jeton-1"; expire() jetonu geçersiz kılar. */
function mockAdmin(loginStatus?: number, stats: () => Response = () => Response.json(STATS)) {
  const seen: { path: string; auth: string | null; method: string; body: unknown }[] = [];
  let refuse = false; // değişiklik kaydedilemesin
  let valid = true;
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit = {}) => {
      const path = url.replace("/api", "");
      const auth = new Headers(init.headers).get("Authorization");
      seen.push({ path, auth, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body as string) : null });
      if (path === "/admin/login") {
        if (loginStatus) return new Response("{}", { status: loginStatus });
        const { password } = JSON.parse(init.body as string) as { password: string };
        return password === "dogru-sifre-12" ? Response.json({ token: "jeton-1", expires_in: 1 }) : new Response("{}", { status: 401 });
      }
      if (auth !== "Bearer jeton-1" || !valid) return new Response("{}", { status: 401 });
      if (path === "/admin/stats") return stats();
      if (init.method === "PATCH") {
        if (refuse) return new Response("{}", { status: 500 });
        const change = JSON.parse(init.body as string) as { admin_note?: string };
        // Sunucu notu maskeler; ekranda onun döndürdüğü görünmeli.
        if (change.admin_note) change.admin_note = change.admin_note.replace(/\d{7,}/, "[numara]");
        const id = Number(path.split("/").at(-1));
        // Sunucu sohbetin soru sayısını PATCH cevabında göndermez.
        const { conversation_size: _, ...saved } = question(id, "kaynak_yok", { ...FOLLOW_UP, ...change });
        return Response.json(path.includes("/questions/") ? saved : { ...item(id, "down"), ...change });
      }
      if (path.includes(".csv")) return new Response("\ufeff\"id\"\r\n");
      if (path.startsWith("/admin/questions")) {
        if (path.includes("conversation=ozet-1&limit=100&before_id=8"))
          return Response.json({ items: [question(5, "yanit", { query: "ÇAP şartı ne?", answer: LONG_ANSWER })], next_before_id: null });
        if (path.includes("conversation=ozet-1")) return Response.json({ items: [question(8, "kaynak_yok", FOLLOW_UP)], next_before_id: 8 });
        if (path.includes("status=hata"))
          return Response.json({ items: [question(4, "hata", { answer: "" }), question(3, "yanit", { answer: "" })], next_before_id: null });
        if (path.includes("language=en")) return Response.json({ items: [], next_before_id: null });
        if (path.includes("before_id=7")) return Response.json({ items: [question(6, "kaynak_yok")], next_before_id: null });
        return Response.json({ items: [question(8, "kaynak_yok", FOLLOW_UP), question(7, "bolum_gerekli", { program: "", sources: [] })], next_before_id: 7 });
      }
      if (path.includes("rating=up")) return Response.json({ items: [], next_before_id: null });
      if (path.includes("before_id=2")) return Response.json({ items: [item(1, "up")], next_before_id: null });
      if (path.startsWith("/admin/feedback")) return Response.json({ items: [item(3, "up"), item(2, "down")], next_before_id: 2 });
      return Response.json({ status: "ok" });
    }),
  );
  return { seen, expire: () => (valid = false), refuse: (value: boolean) => (refuse = value) };
}

async function open() {
  const { default: AdminPage } = await import("@/admin/AdminPage"); // jeton modül yüklenirken okunur
  const { I18nProvider: Provider } = (await import("@/i18n")) as { I18nProvider: typeof I18nProvider };
  render(
    <Provider>
      <AdminPage />
    </Provider>,
  );
}
const signIn = async (password = "dogru-sifre-12") => {
  await userEvent.type(screen.getByLabelText("Yönetici şifresi"), password);
  await userEvent.click(screen.getByRole("button", { name: "Giriş yap" }));
};

const openTab = async (name: string) => userEvent.click(await screen.findByRole("tab", { name }));

beforeEach(() => {
  sessionStorage.clear();
  vi.resetModules();
});

describe("yönetim paneli", () => {
  it("girişten sonra sayıları ve geri bildirimleri gösterir; şifre saklanmaz", async () => {
    const { seen } = mockAdmin();
    await open();
    await signIn();
    expect(await screen.findByText("1 beğeni, 1 beğenmeme")).toBeInTheDocument();
    await openTab("Geri bildirimler");
    expect(await screen.findByText("Tarih eksik")).toBeInTheDocument();
    expect(document.querySelector('a[href^="https"]')).not.toBeNull();
    expect(document.querySelector('a[href^="javascript"]')).toBeNull();
    expect(seen.find((call) => call.path === "/admin/stats")!.auth).toBe("Bearer jeton-1");
    expect(JSON.stringify({ ...localStorage, ...sessionStorage })).not.toContain("dogru-sifre-12");
  });

  it.each([
    [undefined, "Şifre yanlış."],
    [404, "Yönetim paneli kapalı"],
    [429, "Çok fazla yanlış deneme"],
  ])("giriş olmazsa nedenini söyler (%s)", async (status, text) => {
    mockAdmin(status);
    await open();
    await signIn("yanlis");
    expect(await screen.findByRole("alert")).toHaveTextContent(text);
  });

  it("süzer, eskileri ekler ve boş sonucu söyler", async () => {
    mockAdmin();
    await open();
    await signIn();
    await openTab("Geri bildirimler");
    await userEvent.click(await screen.findByRole("button", { name: "Daha eskileri göster" }));
    expect(await screen.findByText("soru 1")).toBeInTheDocument();
    expect(screen.getByText("soru 3")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Beğeni" }));
    expect(await screen.findByText("Bu süzgeçte geri bildirim yok.")).toBeInTheDocument();
  });

  it("sekmeler fareyle ve ok tuşlarıyla değişir; sayılar bir kez istenir", async () => {
    const { seen } = mockAdmin();
    await open();
    await signIn();
    const summary = await screen.findByRole("tab", { name: "Özet" });
    expect(summary).toHaveAttribute("aria-selected", "true");
    expect(await screen.findByText(/Beğeni, yanıtın doğru olduğunu göstermez/)).toBeInTheDocument();
    expect(screen.queryByText("3.132")).not.toBeInTheDocument();

    await openTab("Sistem");
    expect(screen.getByText("3.132")).toBeInTheDocument();
    expect(screen.getByText("gemini-test")).toBeInTheDocument();
    await userEvent.keyboard("{ArrowRight}"); // sondan başa döner
    expect(summary).toHaveAttribute("aria-selected", "true");
    expect(seen.filter((call) => call.path === "/admin/stats")).toHaveLength(1);
  });

  it("sayılar alınamazsa geri bildirimler yine açılır; yeniden deneme özeti getirir", async () => {
    let broken = true;
    mockAdmin(undefined, () => (broken ? new Response("{}", { status: 500 }) : Response.json(STATS)));
    await open();
    await signIn();
    expect(await screen.findByRole("alert")).toHaveTextContent("Bilgiler alınamadı.");
    await openTab("Geri bildirimler");
    expect(await screen.findByText("soru 3")).toBeInTheDocument();
    await openTab("Özet");
    broken = false;
    await userEvent.click(screen.getByRole("button", { name: "Tekrar dene" }));
    expect(await screen.findByText("1 beğeni, 1 beğenmeme")).toBeInTheDocument();
  });

  it("grafik 30 günü gösterir, seçilen günün sayılarını yazar, tabloda yalnız kayıtlı günler var", async () => {
    mockAdmin();
    await open();
    await signIn();
    const chart = await screen.findByRole("img", { name: "Son 30 gün: 1 beğeni, 1 beğenmeme" });
    const days = chart.querySelectorAll("[data-day]");
    expect(days).toHaveLength(30);
    fireEvent.pointerEnter(days[0]!);
    expect(screen.getByText("0 beğeni, 0 beğenmeme")).toBeInTheDocument();
    fireEvent.pointerLeave(chart);
    expect(screen.getByText("1 beğeni, 1 beğenmeme")).toBeInTheDocument();
    expect(document.querySelectorAll("tbody tr")).toHaveLength(1);
  });

  it("son 30 günde kayıt yoksa boş grafik yerine bunu söyler", async () => {
    mockAdmin(undefined, () => Response.json({ ...STATS, feedback: { ...STATS.feedback, daily: [] } }));
    await open();
    await signIn();
    expect(await screen.findByText("Son 30 günde geri bildirim yok.")).toBeInTheDocument();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("özet cevaplanma oranını, kota ve kesintiyi ayrı gösterir; düğme cevapsızları açar", async () => {
    const { seen } = mockAdmin();
    await open();
    await signIn();
    expect(await screen.findByText("%75")).toBeInTheDocument();
    expect(screen.getByText("4 sorunun 3 tanesi")).toBeInTheDocument();
    expect(screen.getByText("Kota").nextSibling).toHaveTextContent("4");
    expect(screen.getByText("Kesinti").nextSibling).toHaveTextContent("0");
    expect(screen.getByText("İlk kelimeyi bekleme süresi").nextSibling).toHaveTextContent("10 sorudan 9'unda en çok 4,2 sn");
    expect(screen.queryByText("Sohbet")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Cevapsızları göster (1)" }));
    expect(await screen.findByText("kayıtlı soru 8")).toBeInTheDocument();
    expect(seen.at(-1)!.path).toBe("/admin/questions?status=kaynak_yok&status=bolum_gerekli&limit=20");
  });

  it("soru yokken oran yerine çizgi gösterir", async () => {
    const questions = { days: 30, by_status: {}, answered: 0, unanswered: 0, answer_rate: null, first_token_p90_ms: null };
    mockAdmin(undefined, () => Response.json({ ...STATS, questions }));
    await open();
    await signIn();
    expect(await screen.findByText("–")).toBeInTheDocument();
    expect(screen.queryByText("İlk kelimeyi bekleme süresi")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Cevapsızları/ })).not.toBeInTheDocument();
  });

  it("sorular sekmesi kaydı gösterir, süzer ve eskileri aynı süzgeçle ister", async () => {
    const { seen } = mockAdmin();
    await open();
    await signIn();
    await openTab("Sorular");
    const first = (await screen.findByText("kayıtlı soru 8")).closest("li")!;
    expect(first).toHaveTextContent("Kaynak yok");
    expect(first).toHaveTextContent("İşletme");
    expect(first).toHaveTextContent("ilk kelime 1,5 sn, toplam 2,3 sn");
    expect(first).toHaveTextContent("Modelin incelediği belgeler (2)");
    expect(document.querySelector('a[href^="javascript"]')).toBeNull();
    expect(screen.getByText("kayıtlı soru 7").closest("li")).toHaveTextContent("Modele belge gitmedi.");
    // Ölçüm başlamadan önceki kayıtta yalnız toplam süre var.
    expect(screen.getByText("kayıtlı soru 7").closest("li")).toHaveTextContent("2,3 sn");
    expect(screen.getByText("kayıtlı soru 7").closest("li")).not.toHaveTextContent("ilk kelime");

    await userEvent.click(screen.getByRole("button", { name: "Daha eskileri göster" }));
    expect(await screen.findByText("kayıtlı soru 6")).toBeInTheDocument();
    expect(seen.at(-1)!.path).toBe("/admin/questions?limit=20&before_id=7"); // sekme bütün sorularla açılır

    await userEvent.selectOptions(screen.getByLabelText("Durum"), "Yanıtlandı");
    await userEvent.selectOptions(screen.getByLabelText("Bölüm"), "Bölüm seçmeden");
    await userEvent.selectOptions(screen.getByLabelText("Dil"), "English");
    expect(await screen.findByText("Bu süzgeçte soru yok.")).toBeInTheDocument();
    expect(seen.at(-1)!.path).toBe("/admin/questions?language=en&status=yanit&program=&limit=20");
  });

  it("yanıtı ve aynı sohbetin sorularını sırayla gösterir; iş durumu değişince sohbet kaybolmaz", async () => {
    mockAdmin();
    await open();
    await signIn();
    await openTab("Sorular");
    const row = within((await screen.findByText("kayıtlı soru 8")).closest("li")!);
    expect(row.getByText("kayıtlı yanıt 8")).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: /Sohbetin tamamını göster/ })).toHaveLength(1); // tek soruluk sohbette yok

    await userEvent.selectOptions(row.getByLabelText("İş durumu"), "İncelendi");
    await waitFor(() => expect(row.getByLabelText("İş durumu")).toHaveValue("incelendi"));
    await userEvent.click(row.getByRole("button", { name: "Sohbetin tamamını göster (2 soru)" }));
    const list = within(await row.findByRole("list", { name: /Aynı sohbetin soruları/ }));
    const rows = list.getAllByRole("listitem");
    expect(rows.map((item) => item.querySelector(".font-semibold")!.textContent)).toEqual(["ÇAP şartı ne?", "kayıtlı soru 8"]);
    expect(rows[1]).toHaveAttribute("aria-current", "true");
    expect(rows[0]).not.toHaveTextContent("Sayın öğrencimiz"); // sohbet ekranında da gösterilmez

    const more = list.getByRole("button", { name: "Yanıtın tamamını göster" });
    await userEvent.click(more);
    expect(more).toHaveAttribute("aria-expanded", "true");
    await userEvent.click(row.getByRole("button", { name: "Sohbeti gizle" }));
    expect(row.queryByRole("list", { name: /Aynı sohbetin soruları/ })).not.toBeInTheDocument();
  });

  it("yanıt metni yoksa nedenini söyler", async () => {
    mockAdmin();
    await open();
    await signIn();
    await openTab("Sorular");
    await userEvent.selectOptions(await screen.findByLabelText("Durum"), "Sunucu hatası");
    expect((await screen.findByText("kayıtlı soru 4")).closest("li")).toHaveTextContent("öğrenciye yanıt gitmedi");
    expect(screen.getByText("kayıtlı soru 3").closest("li")).toHaveTextContent("yanıtlar kaydedilmeye başlamadan önce soruldu");
  });

  it("iş durumu seçilince, not Kaydet ile kaydedilir; ekranda sunucunun döndürdüğü görünür", async () => {
    const { seen, refuse } = mockAdmin();
    await open();
    await signIn();
    await openTab("Sorular");
    const row = within((await screen.findByText("kayıtlı soru 8")).closest("li")!);
    await userEvent.selectOptions(row.getByLabelText("İş durumu"), "İncelendi");
    await waitFor(() => expect(row.getByLabelText("İş durumu")).toHaveValue("incelendi"));
    expect(seen.at(-1)).toMatchObject({ path: "/admin/questions/8", method: "PATCH", body: { review: "incelendi" } });
    expect(screen.getByText("kayıtlı soru 7")).toBeInTheDocument(); // liste baştan istenmez

    await userEvent.click(row.getByRole("button", { name: "Not ekle" }));
    await userEvent.type(row.getByLabelText("Yönetici notu"), "no 2110205012");
    refuse(true);
    await userEvent.click(row.getByRole("button", { name: "Kaydet" }));
    expect(await row.findByRole("alert")).toHaveTextContent("Kaydedilemedi");
    expect(row.getByLabelText("Yönetici notu")).toHaveValue("no 2110205012"); // yazılan kaybolmaz
    refuse(false);
    await userEvent.click(row.getByRole("button", { name: "Kaydet" }));
    expect(await row.findByText("no [numara]")).toBeInTheDocument();
    expect(row.queryByRole("alert")).not.toBeInTheDocument();
    expect(row.getByRole("button", { name: "Notu düzenle" })).toBeInTheDocument();
  });

  it("arama yazmayı bırakınca gider; CSV ekrandaki süzgeçle ve jetonla indirilir", async () => {
    const { seen } = mockAdmin();
    const saved: string[] = [];
    URL.createObjectURL = vi.fn(() => "blob:dosya");
    URL.revokeObjectURL = vi.fn();
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
      saved.push(this.download);
    });
    await open();
    await signIn();
    await openTab("Geri bildirimler");
    await screen.findByText("soru 3");
    await userEvent.type(screen.getByLabelText("Metinde ara"), "staj günü");
    await waitFor(() => expect(seen.at(-1)!.path).toBe("/admin/feedback?q=staj+g%C3%BCn%C3%BC&limit=20"));
    expect(seen.filter((call) => call.path.includes("q="))).toHaveLength(1);
    await userEvent.selectOptions(screen.getAllByLabelText("İş durumu")[0]!, "Yeni");
    await userEvent.click(screen.getByRole("button", { name: "CSV indir" }));
    await waitFor(() => expect(saved).toHaveLength(1));
    expect(saved[0]).toMatch(/^geri-bildirimler-\d{4}-\d\d-\d\d\.csv$/);
    expect(seen.at(-1)).toMatchObject({ path: "/admin/feedback.csv?review=yeni&q=staj+g%C3%BCn%C3%BC", auth: "Bearer jeton-1" });
  });

  it("öğrencinin seçtiği nedeni gösterir ve ona göre süzer", async () => {
    const { seen } = mockAdmin();
    await open();
    await signIn();
    await openTab("Geri bildirimler");
    const down = (await screen.findByText("soru 2")).closest("li")!;
    expect(down).toHaveTextContent("Kullanıcının nedeni: Eski bilgi");
    expect(screen.getByText("soru 3").closest("li")).not.toHaveTextContent("Kullanıcının nedeni");
    await userEvent.selectOptions(screen.getByLabelText("Kullanıcının nedeni"), "Yanlış");
    await waitFor(() => expect(seen.at(-1)!.path).toBe("/admin/feedback?user_reason=yanlis&limit=20"));
  });

  it("kaydederken oturum bitmişse giriş ekranına döner", async () => {
    const server = mockAdmin();
    await open();
    await signIn();
    await openTab("Sorular");
    const row = within((await screen.findByText("kayıtlı soru 8")).closest("li")!);
    server.expire();
    await userEvent.selectOptions(row.getByLabelText("İş durumu"), "Düzeltildi");
    expect(await screen.findByText(/Oturumun süresi doldu/)).toBeInTheDocument();
  });

  it("oturum bitince giriş ekranına döner, çıkış jetonu siler", async () => {
    const server = mockAdmin();
    await open();
    await signIn();
    await openTab("Geri bildirimler");
    await screen.findByText("soru 3");
    server.expire();
    await userEvent.click(screen.getByRole("button", { name: "Beğenmeme" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Oturumun süresi doldu");
    expect(sessionStorage).toHaveLength(0);
  });

  it("çıkış yapınca sunucuya haber verir ve jetonu siler", async () => {
    const { seen } = mockAdmin();
    await open();
    await signIn();
    await openTab("Geri bildirimler");
    await screen.findByText("soru 3");
    await userEvent.click(screen.getByRole("button", { name: "Çıkış yap" }));
    expect(screen.getByLabelText("Yönetici şifresi")).toBeInTheDocument();
    await waitFor(() => expect(sessionStorage).toHaveLength(0));
    expect(seen.at(-1)).toMatchObject({ path: "/admin/logout", auth: "Bearer jeton-1" });
  });
});
