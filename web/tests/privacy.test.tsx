import { readFileSync } from "node:fs";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { App } from "@/App";
import PrivacyPage from "@/components/PrivacyPage";
import { OPEN_DETAILS, PRIVACY_SECTIONS } from "@/config/privacy";
import { I18nProvider } from "@/i18n";
import { ThemeProvider } from "@/lib/theme";
import { mockApi } from "./helpers";

const show = (page: React.ReactNode) =>
  render(
    <ThemeProvider>
      <I18nProvider>{page}</I18nProvider>
    </ThemeProvider>,
  );

describe("gizlilik sayfası", () => {
  it("sohbet ekranından yeni sekmede açılır, yazılan yanıt kesilmez", () => {
    mockApi();
    show(<App />);
    const link = screen.getAllByRole("link", { name: /Gizlilik ve KVKK/ })[0]!;
    expect(link).toHaveAttribute("href", "#/gizlilik");
    expect(link).toHaveAttribute("target", "_blank");
  });

  it("taslak olduğunu ve belirlenmemiş bilgileri açıkça gösterir", () => {
    show(<PrivacyPage />);
    expect(screen.getByRole("note")).toHaveTextContent("Taslak metin");
    expect(screen.getByText("İletişim adresi").nextSibling).toHaveTextContent("Henüz belirlenmedi");
    expect(screen.getAllByText("Henüz belirlenmedi")).toHaveLength(OPEN_DETAILS.filter((item) => !item.value).length);
  });

  it("bütün metin İngilizceye de geçer", async () => {
    show(<PrivacyPage />);
    await userEvent.click(screen.getByRole("button", { name: /İngilizceye geç/ }));
    for (const { title } of PRIVACY_SECTIONS) expect(screen.getByRole("heading", { name: title.en })).toBeInTheDocument();
    expect(screen.getAllByText("Not decided yet")).toHaveLength(OPEN_DETAILS.filter((item) => !item.value).length);
  });

  it("metindeki 90 gün ve 50 sohbet koddaki değerlerle aynıdır", () => {
    const text = JSON.stringify(PRIVACY_SECTIONS);
    const days = /RETENTION_DAYS = (\d+)/.exec(readFileSync("../core/privacy.py", "utf8"))![1];
    const chats = /MAX_SAVED = (\d+)/.exec(readFileSync("src/chat/store.ts", "utf8"))![1];
    expect(text).toContain(`${days} gün sonra silinir`);
    expect(text).toContain(`${days} days`);
    expect(text).toContain(`son ${chats} sohbet`);
    expect(text).toContain(`last ${chats} chats`);
  });
});
