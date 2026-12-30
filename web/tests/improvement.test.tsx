import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { Candidate, Group } from "@/admin/api";
import { Improvement } from "@/admin/Improvement";
import { I18nProvider } from "@/i18n";

const tracking = { review: "yeni", admin_note: "", reason: "", user_reason: "" } as const;
const GROUP: Group = {
  query: "staj defteri nereye teslim edilir",
  count: 12,
  last_at: "2026-12-24T18:00:00+00:00",
  reason: "",
  question_ids: [9, 4],
  feedback_ids: [2],
  records: [
    { kind: "question", id: 9, created_at: "2026-12-24T18:00:00+00:00", query: "staj defteri teslim", status: "kaynak_yok", answer: "Bilgi bulunamadı.", conversation: "", conversation_size: 1, program: "isletme", language: "tr", duration_ms: 1000, first_token_ms: null, sources: [], ...tracking },
    { kind: "feedback", id: 2, created_at: "2026-12-23T18:00:00+00:00", rating: "down", query: "staj defterini teslim", answer: "Yanlış cevap metni", note: "", sources: [], language: "tr", model: "m", ...tracking },
  ],
};

/** Grupları ve adayları tutan küçük bir sunucu; addStatus aday eklemeyi reddettirir. */
function serve(options: { addStatus?: number } = {}) {
  const calls: { method: string; path: string; body: Record<string, unknown> | null }[] = [];
  let groups = [GROUP];
  let candidates: Candidate[] = [];
  const state = { expired: false, addStatus: options.addStatus };
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit = {}) => {
      const path = url.replace("/api", "");
      const method = init.method ?? "GET";
      const body = init.body ? (JSON.parse(init.body as string) as Record<string, unknown>) : null;
      calls.push({ method, path, body });
      if (state.expired) return new Response("{}", { status: 401 });
      if (path === "/admin/groups" && method === "PATCH") {
        groups = body!.review ? [] : groups.map((group) => ({ ...group, reason: body!.reason as Group["reason"] }));
        return Response.json({ changed: 3 });
      }
      if (path === "/admin/groups") return Response.json({ items: groups, total: groups.length });
      if (method === "POST") {
        if (state.addStatus) return new Response("{}", { status: state.addStatus });
        candidates = [{ ...(body as unknown as Candidate), id: 7, created_at: "2026-12-26T00:00:00+00:00" }];
        return Response.json(candidates[0], { status: 201 });
      }
      if (method === "DELETE") candidates = [];
      return Response.json({ items: candidates });
    }),
  );
  return { calls, state };
}

const open = (onExpired = vi.fn()) => {
  render(
    <I18nProvider>
      <Improvement onExpired={onExpired} />
    </I18nProvider>,
  );
  return onExpired;
};
const fillForm = async () => {
  await userEvent.click(await screen.findByRole("button", { name: "Test adayı yap" }));
  await userEvent.type(screen.getByLabelText("Beklenen cevap"), "Bölüm sekreterliğine.");
};

describe("gelişim sekmesi", () => {
  it("grubu kayıtlarıyla gösterir, neden bütün kayıtlara gider, düzeltilen grup listeden çıkar", async () => {
    const { calls } = serve();
    open();
    expect(await screen.findByText(GROUP.query)).toBeInTheDocument();
    expect(screen.getByText(/12 kayıt/)).toBeInTheDocument();
    expect(screen.getByText("Son 2 kaydı göster")).toBeInTheDocument();
    expect(screen.getByText("Yanlış cevap metni")).toBeInTheDocument();

    await userEvent.selectOptions(screen.getByLabelText("Neden"), "Arama bulamadı");
    await waitFor(() => expect(screen.getByLabelText("Neden")).toHaveValue("arama_bulamadi"));
    expect(calls.find((call) => call.method === "PATCH")!.body).toEqual({ question_ids: [9, 4], feedback_ids: [2], reason: "arama_bulamadi" });

    await userEvent.click(screen.getByRole("button", { name: "Düzeltildi" }));
    expect(await screen.findByText("Bekleyen cevapsız soru yok.")).toBeInTheDocument();
  });

  it("onay verilmeden aday kaydedilmez; kaydedilince listede görünür ve silinebilir", async () => {
    const { calls } = serve();
    open();
    await fillForm();
    const query = screen.getByLabelText(/^Soru \(/);
    expect(query).toHaveValue(GROUP.query);
    await userEvent.clear(query);
    await userEvent.type(query, "Staj defteri nereye verilir?");
    const save = screen.getByRole("button", { name: "Aday olarak kaydet" });
    expect(save).toBeDisabled();
    await userEvent.click(screen.getByRole("checkbox", { name: /kişisel bilgi yok/ }));
    await userEvent.click(save);

    expect(await screen.findByText("Test adaylarına eklendi.")).toBeInTheDocument();
    expect(calls.find((call) => call.method === "POST")!.body).toEqual({
      query: "Staj defteri nereye verilir?",
      expected_answer: "Bölüm sekreterliğine.",
      source_url: "",
      program: "isletme",
      language: "tr",
      reason: "",
      no_personal_data: true,
    });
    const item = within((await screen.findByText("Staj defteri nereye verilir?")).closest("li")!);
    await userEvent.click(item.getByRole("button", { name: "Sil" }));
    await userEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Sil" }));
    expect(await screen.findByText(/Henüz test adayı yok/)).toBeInTheDocument();
    expect(calls.some((call) => call.method === "DELETE" && call.path === "/admin/candidates/7")).toBe(true);
  });

  it.each([
    [400, /etiket kalmış/],
    [409, /zaten test adayı/],
    [500, /Kaydedilemedi/],
  ])("sunucu reddederse nedenini söyler, yazılan kaybolmaz (%d)", async (addStatus, text) => {
    serve({ addStatus });
    open();
    await fillForm();
    await userEvent.click(screen.getByRole("checkbox"));
    await userEvent.click(screen.getByRole("button", { name: "Aday olarak kaydet" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(text);
    expect(screen.getByLabelText("Beklenen cevap")).toHaveValue("Bölüm sekreterliğine.");
    expect(screen.getByRole("button", { name: "Aday olarak kaydet" })).toBeEnabled();
  });

  it("oturum bitmişse giriş ekranına döndürür", async () => {
    const { state } = serve();
    const onExpired = open();
    await screen.findByText(GROUP.query);
    state.expired = true;
    await userEvent.selectOptions(screen.getByLabelText("Neden"), "Belge yok");
    await waitFor(() => expect(onExpired).toHaveBeenCalled());
  });
});
