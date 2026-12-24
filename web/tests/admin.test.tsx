import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { I18nProvider } from "@/i18n";

const STATS = {
  feedback: { total: 3, up: 1, down: 2, daily: [{ day: "2026-12-24", up: 1, down: 1 }] },
  data: { documents: 330, chunks: 3132, last_crawled: "2026-12-24" },
  model: "gemini-test",
};
const item = (id: number, rating: "up" | "down") => ({
  id,
  created_at: "2026-12-24T18:00:00+00:00",
  rating,
  query: `soru ${id}`,
  answer: "Sayın öğrencimiz,\nCevap metni.",
  note: rating === "down" ? "Tarih eksik" : "",
  sources: ["https://content.duzce.edu.tr/file/1", "javascript:alert(1)"],
  language: "tr",
  model: "gemini-test",
});

/** Küçük bir sunucu: şifre "dogru-sifre-12", jeton "jeton-1"; expire() jetonu geçersiz kılar. */
function mockAdmin(loginStatus?: number) {
  const seen: { path: string; auth: string | null }[] = [];
  let valid = true;
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit = {}) => {
      const path = url.replace("/api", "");
      const auth = new Headers(init.headers).get("Authorization");
      seen.push({ path, auth });
      if (path === "/admin/login") {
        if (loginStatus) return new Response("{}", { status: loginStatus });
        const { password } = JSON.parse(init.body as string) as { password: string };
        return password === "dogru-sifre-12" ? Response.json({ token: "jeton-1", expires_in: 1 }) : new Response("{}", { status: 401 });
      }
      if (auth !== "Bearer jeton-1" || !valid) return new Response("{}", { status: 401 });
      if (path === "/admin/stats") return Response.json(STATS);
      if (path.includes("rating=up")) return Response.json({ items: [], next_before_id: null });
      if (path.includes("before_id=2")) return Response.json({ items: [item(1, "up")], next_before_id: null });
      if (path.startsWith("/admin/feedback")) return Response.json({ items: [item(3, "up"), item(2, "down")], next_before_id: 2 });
      return Response.json({ status: "ok" });
    }),
  );
  return { seen, expire: () => (valid = false) };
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
    expect(screen.getByText("3.132")).toBeInTheDocument();
    expect(await screen.findByText("Tarih eksik")).toBeInTheDocument();
    expect(seen.find((call) => call.path === "/admin/stats")!.auth).toBe("Bearer jeton-1");
    expect(JSON.stringify({ ...localStorage, ...sessionStorage })).not.toContain("dogru-sifre-12");
    expect(document.querySelector('a[href^="javascript"]')).toBeNull();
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
    await userEvent.click(await screen.findByRole("button", { name: "Daha eskileri göster" }));
    expect(await screen.findByText("soru 1")).toBeInTheDocument();
    expect(screen.getByText("soru 3")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Beğeni" }));
    expect(await screen.findByText("Bu süzgeçte geri bildirim yok.")).toBeInTheDocument();
  });

  it("oturum bitince giriş ekranına döner, çıkış jetonu siler", async () => {
    const server = mockAdmin();
    await open();
    await signIn();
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
    await screen.findByText("soru 3");
    await userEvent.click(screen.getByRole("button", { name: "Çıkış yap" }));
    expect(screen.getByLabelText("Yönetici şifresi")).toBeInTheDocument();
    await waitFor(() => expect(sessionStorage).toHaveLength(0));
    expect(seen.at(-1)).toEqual({ path: "/admin/logout", auth: "Bearer jeton-1" });
  });
});
