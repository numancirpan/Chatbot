import { afterEach, describe, expect, it, vi } from "vitest";
import { createChatStore, UNDO_MS, type AssistantMessage } from "@/chat/store";
import { ANSWER, answerEvents, event, hanging, mockApi, streamOf } from "./helpers";

const BM = "bilgisayar_muhendisligi";
const create = () => createChatStore();
const last = (store: ReturnType<typeof create>) => store.getState().active.messages.at(-1) as AssistantMessage;

afterEach(() => void vi.useRealTimers());

describe("sohbet deposu", () => {
  it("soru ve cevabı ekler, başlığı sorudan alır, tarayıcıda saklar", async () => {
    mockApi();
    const store = create();
    await store.send("  Yaz okulunda en fazla kaç AKTS alabilirim?  ", "tr", BM);
    expect(last(store)).toMatchObject({ status: "done", text: ANSWER, sources: [{ number: 1 }] });
    expect(store.getState().sessions[0]!.title).toBe("Yaz okulunda en fazla kaç AKTS alabilirim?");
    expect(create().getState().sessions[0]!.messages).toHaveLength(2);
  });

  it("tek harflik soruyu göndermez (sunucu en az 2 karakter istiyor)", async () => {
    const calls = mockApi();
    const store = create();
    await store.send(" a ", "tr", BM);
    expect(calls).toHaveLength(0);
    expect(store.getState().active.messages).toHaveLength(0);
  });

  it("durdurunca o ana kadar gelen metin kalır ve yeni soru sorulabilir", async () => {
    mockApi(hanging([event("token", "En fazla 24")]));
    const store = create();
    const pending = store.send("Kaç AKTS?", "tr", BM);
    await vi.waitFor(() => expect(last(store).text).toBe("En fazla 24"));
    store.stop();
    await pending;
    expect(last(store)).toMatchObject({ status: "stopped", text: "En fazla 24" });
    mockApi();
    await store.send("Peki staj?", "tr", BM);
    expect(last(store).status).toBe("done");
  });

  it("cevap yazılırken ikinci soruyu göndermez", async () => {
    const calls = mockApi(hanging([]));
    const store = create();
    const pending = store.send("Birinci", "tr", BM);
    await store.send("İkinci", "tr", BM);
    expect(calls.filter((call) => call.path === "/chat/stream")).toHaveLength(1);
    store.stop();
    await pending;
  });

  it("yeniden üretince eski cevap gider, aynı soru yeniden sorulur", async () => {
    const calls = mockApi();
    const store = create();
    await store.send("Kaç AKTS?", "tr", BM);
    const first = last(store).id;
    await store.regenerate("tr", BM);
    expect(store.getState().active.messages).toHaveLength(2);
    expect(last(store).id).not.toBe(first);
    const asked = calls.filter((call) => call.path === "/chat/stream");
    expect(asked.map((call) => call.body.query)).toEqual(["Kaç AKTS?", "Kaç AKTS?"]);
  });

  it("ilk soruyu yeniden üretirken önce sunucu hafızasını siler; silinemezse yine sorar", async () => {
    const calls = mockApi();
    const store = create();
    await store.send("Kaç AKTS?", "tr", BM);
    await store.regenerate("tr", BM);
    expect(calls.map((call) => call.path)).toEqual(["/chat/stream", "/reset-memory", "/chat/stream"]);
    expect(calls[1]!.body.session_id).toBe(calls[2]!.body.session_id);

    const working = fetch;
    vi.stubGlobal("fetch", (url: string, init?: RequestInit) =>
      url.endsWith("/reset-memory") ? Promise.reject(new TypeError("ağ yok")) : working(url, init),
    );
    await store.regenerate("tr", BM);
    expect(last(store)).toMatchObject({ status: "done", text: ANSWER });
  });

  it("sonraki soruyu yeniden üretirken hafızayı korur; bölüm yeni seçildiyse siler", async () => {
    const calls = mockApi();
    const store = create();
    await store.send("Staj kaç gün?", "tr", BM);
    await store.send("Peki yaz okulunda?", "tr", BM);
    await store.regenerate("tr", BM);
    expect(calls.some((call) => call.path === "/reset-memory")).toBe(false);
    await store.regenerate("tr", "isletme");
    expect(calls.filter((call) => call.path === "/reset-memory")).toHaveLength(1);
  });

  it("hafıza silinirken durdurulursa soru gönderilmez", async () => {
    const calls = mockApi();
    const store = create();
    await store.send("Kaç AKTS?", "tr", BM);
    const pending = store.regenerate("tr", BM);
    store.stop();
    await pending;
    expect(last(store).status).toBe("stopped");
    expect(calls.filter((call) => call.path === "/chat/stream")).toHaveLength(1);
  });

  it("başka sohbete geçilse de cevap kendi sohbetine yazılır", async () => {
    let release = () => {};
    const gate = new Promise<void>((resolve) => (release = resolve));
    mockApi(async () => {
      await gate;
      return new Response(streamOf(answerEvents().join("")));
    });
    const store = create();
    const first = store.getState().active.id;
    const pending = store.send("Kaç AKTS?", "tr", BM);
    store.newChat();
    release();
    await pending;
    expect(store.getState().active.messages).toHaveLength(0);
    store.open(first);
    expect(last(store)).toMatchObject({ status: "done", text: ANSWER });
  });

  it("yarım kalan cevap, sayfa yenilenince durdurulmuş görünür", async () => {
    mockApi(hanging([]));
    const store = create();
    void store.send("Kaç AKTS?", "tr", BM);
    const reloaded = create().getState().sessions[0]!.messages.at(-1) as AssistantMessage;
    expect(reloaded.status).toBe("stopped");
    store.stop();
  });

  it("silince listeden ve tarayıcıdan gider, geri alma süresi dolunca sunucu hafızası da sıfırlanır", async () => {
    const calls = mockApi();
    const store = create();
    await store.send("Kaç AKTS?", "tr", BM);
    const { id } = store.getState().active;
    vi.useFakeTimers();
    store.remove(id);
    expect(store.getState().sessions).toHaveLength(0);
    expect(store.getState().active.id).not.toBe(id);
    expect(create().getState().sessions).toHaveLength(0);
    expect(calls.at(-1)!.path).toBe("/chat/stream");
    vi.advanceTimersByTime(UNDO_MS);
    expect(store.getState().removed).toBeNull();
    expect(calls.at(-1)).toMatchObject({ path: "/reset-memory", body: { session_id: `${id}.${BM}` } });
  });

  it("silme geri alınınca sohbet yerine döner, yeniden açılır ve sunucu hafızası silinmez", async () => {
    const calls = mockApi();
    const store = create();
    await store.send("Birinci soru", "tr", BM);
    const first = store.getState().active;
    store.newChat();
    await new Promise((resolve) => setTimeout(resolve, 5)); // farklı saat damgası
    await store.send("İkinci soru", "tr", BM);
    const second = store.getState().active;
    vi.useFakeTimers();

    store.remove(first.id);
    store.undoRemove();
    expect(store.getState().sessions.map((item) => item.title)).toEqual(["İkinci soru", "Birinci soru"]);
    expect(store.getState().active.id).toBe(second.id); // açık olmayan sohbet geri gelince ekran değişmez

    store.remove(second.id);
    expect(store.getState().active.messages).toHaveLength(0);
    store.undoRemove();
    expect(store.getState().active.id).toBe(second.id);
    expect(create().getState().sessions).toHaveLength(2);
    vi.advanceTimersByTime(UNDO_MS * 2);
    expect(calls.some((call) => call.path === "/reset-memory")).toBe(false);
  });

  it("arka arkaya silinince yalnızca sonuncusu geri alınır, öncekinin hafızası hemen silinir", async () => {
    const calls = mockApi();
    const store = create();
    await store.send("Birinci soru", "tr", BM);
    const first = store.getState().active.id;
    store.newChat();
    await store.send("İkinci soru", "tr", BM);
    const second = store.getState().active.id;
    store.remove(first);
    store.remove(second);
    expect(store.getState().removed!.id).toBe(second);
    expect(calls.filter((call) => call.path === "/reset-memory").map((call) => call.body.session_id)).toEqual([`${first}.${BM}`]);
    store.undoRemove();
  });

  it("cevap yazılırken silinen sohbet geri alınınca durdurulmuş görünür", async () => {
    mockApi(hanging([event("token", "En fazla")]));
    const store = create();
    const pending = store.send("Kaç AKTS?", "tr", BM);
    await vi.waitFor(() => expect(last(store).text).toBe("En fazla"));
    store.remove(store.getState().active.id);
    await pending;
    store.undoRemove();
    expect(last(store)).toMatchObject({ status: "stopped", text: "En fazla" });
  });

  it("önceki sürümün kaydettiği sohbetler açılır ve silinmez", () => {
    // main'deki 2422aa6 sürümünün yazdığı kayıt; ilk mesajda bölüm alanı yok (daha da eski sürüm).
    const answer = { role: "assistant", sources: [{ title: "Staj", url: "https://bm.mf.duzce.edu.tr/sayfa/4a82/staj", number: 1 }] };
    const old = [
      {
        id: "eski-2",
        title: "Yaz okulunda en fazla kaç AKTS alabilirim?",
        updatedAt: 1766900000000,
        messages: [
          { id: "a", role: "user", text: "Yaz okulunda en fazla kaç AKTS alabilirim?", createdAt: 1766899990000 },
          { ...answer, id: "b", text: "24 AKTS. [Kaynak 1]", kind: "answer", createdAt: 1766899991000, language: "tr", program: BM, status: "done", feedback: "up" },
        ],
      },
      {
        id: "eski-1",
        title: "Staj kaç gün?",
        updatedAt: 1766000000000,
        messages: [
          { id: "c", role: "user", text: "Staj kaç gün?", createdAt: 1765999990000 },
          { ...answer, id: "d", text: "25 iş günü.", createdAt: 1765999991000, language: "tr", status: "done" },
        ],
      },
    ];
    localStorage.setItem("asistan.sohbetler", JSON.stringify(old));
    const store = create();
    expect(store.getState().sessions).toEqual(old);
    store.open("eski-1");
    expect(last(store).text).toBe("25 iş günü.");
    expect(JSON.parse(localStorage.getItem("asistan.sohbetler")!)).toEqual(old);
  });

  it("geri bildirim soruyu, cevabın aslını ve kaynak adreslerini gönderir", async () => {
    const calls = mockApi();
    const store = create();
    await store.send("Kaç AKTS?", "tr", BM);
    await store.rate(last(store).id, "down", "Tarih eksik");
    expect(calls.at(-1)).toMatchObject({
      path: "/feedback",
      body: {
        rating: "down",
        query: "Kaç AKTS?",
        answer: ANSWER,
        note: "Tarih eksik",
        sources: ["https://content.duzce.edu.tr/file/1"],
        language: "tr",
      },
    });
    expect(last(store).feedback).toBe("down");
  });

  it("bozuk kayıt uygulamayı düşürmez", () => {
    localStorage.setItem("asistan.sohbetler", "{bozuk");
    expect(create().getState().sessions).toEqual([]);
  });

  it("bölüm değişince soru yeni bölümle ve ayrı sunucu oturumuyla gider, silinince ikisi de temizlenir", async () => {
    const calls = mockApi();
    const store = create();
    await store.send("Staj kaç gün?", "tr", BM);
    await store.send("Staj kaç gün?", "tr", "");
    const { id } = store.getState().active;
    vi.useFakeTimers();
    const chats = calls.filter((call) => call.path === "/chat/stream").map((call) => call.body);
    expect(chats).toMatchObject([
      { program_scope: BM, session_id: `${id}.${BM}` },
      { program_scope: null, session_id: `${id}.genel` },
    ]);
    store.remove(id);
    vi.advanceTimersByTime(UNDO_MS);
    const cleared = calls.filter((call) => call.path === "/reset-memory").map((call) => call.body.session_id);
    expect(cleared).toEqual([`${id}.${BM}`, `${id}.genel`]);
  });
});
