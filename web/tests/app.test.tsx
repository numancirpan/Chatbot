import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "@/App";
import { groupByAge } from "@/components/History";
import { sampleQuestionsFor, site } from "@/config/site";
import { I18nProvider } from "@/i18n";
import { ThemeProvider } from "@/lib/theme";
import { answerEvents, BUSY, event, hanging, limited, mockApi, NO_ANSWER, SOURCE, streamOf } from "./helpers";

const open = () =>
  render(
    <ThemeProvider>
      <I18nProvider>
        <App />
      </I18nProvider>
    </ThemeProvider>,
  );
const respond = (cevap: string, kaynaklar: unknown[]) => () => new Response(streamOf(answerEvents(cevap, kaynaklar).join("")));
const ask = async (text: string) => {
  await userEvent.type(screen.getByLabelText("Sorunuz"), text);
  await userEvent.keyboard("{Enter}");
};

describe("karşılama", () => {
  it("örnek soruya basınca soru gider, cevap kaynağıyla gelir", async () => {
    const calls = mockApi();
    open();
    const question = sampleQuestionsFor(site.defaultProgram)[2]!.question.tr;
    await userEvent.click(screen.getByRole("button", { name: new RegExp(question.replace("?", "\\?")) }));
    const link = await screen.findByRole("link", { name: /Yaz Okulu Yönergesi/ });
    expect(link).toHaveAttribute("href", SOURCE.url);
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
    expect(calls.find((call) => call.path === "/chat/stream")!.body.query).toBe(question);
  });

  it("örnek sorular seçilen bölüme göre değişir", async () => {
    mockApi();
    open();
    expect(screen.getByRole("button", { name: "Zorunlu staj kaç iş günü?" })).toBeInTheDocument();
    await userEvent.selectOptions(screen.getByLabelText("Bölüm"), "Makine Mühendisliği");
    expect(screen.queryByRole("button", { name: "Zorunlu staj kaç iş günü?" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Dönem içinde staj yapabilir miyim?" })).toBeInTheDocument();
  });

  it("yazdıkça binanın pencereleri yanar", async () => {
    mockApi();
    const { container } = open();
    const lit = () => container.querySelectorAll('[data-house] [data-lit="true"]').length;
    expect(lit()).toBe(0);
    await userEvent.type(screen.getByLabelText("Sorunuz"), "Staj");
    expect(lit()).toBe(1);
    await userEvent.type(screen.getByLabelText("Sorunuz"), " kaç iş günü sürüyor");
    expect(lit()).toBe(6);
  });

  it("Shift+Enter alt satıra geçer, tek harf gönderilmez", async () => {
    const calls = mockApi();
    open();
    await ask("a");
    expect(calls.some((call) => call.path === "/chat/stream")).toBe(false);
    await userEvent.type(screen.getByLabelText("Sorunuz"), "{Shift>}{Enter}{/Shift}b");
    expect(screen.getByLabelText("Sorunuz")).toHaveValue("a\nb");
  });

  it("soruların kaydedildiğini söyler; ?deneme=1 ile açılınca kaydettirmez ve bunu yazar", async () => {
    const calls = mockApi();
    const { unmount } = open();
    expect(screen.getByText(/Sorular ve yanıtlar, .* 90 gün sonra silinir; kişisel bilgi yazmayın/)).toBeInTheDocument();
    await ask("Kaç AKTS?");
    expect(calls.findLast((call) => call.path === "/chat/stream")!.body).not.toHaveProperty("deneme");
    unmount();

    window.history.replaceState(null, "", "/?deneme=1");
    try {
      localStorage.removeItem("asistan.sohbetler");
      open();
      expect(screen.getByText(/Deneme modu: sorular ve yanıtlar kaydedilmez/)).toBeInTheDocument();
      expect(screen.queryByText(/90 gün sonra silinir/)).not.toBeInTheDocument();
      await ask("Kaç AKTS?");
      expect(calls.findLast((call) => call.path === "/chat/stream")!.body.deneme).toBe(true);
    } finally {
      window.history.replaceState(null, "", "/");
    }
  });

  it("dil düğmesi metinleri ve sunucuya giden dili değiştirir", async () => {
    const calls = mockApi();
    open();
    await userEvent.click(screen.getByRole("button", { name: /İngilizceye geç/ }));
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(site.welcome.title.en);
    expect(document.documentElement.lang).toBe("en");
    await userEvent.type(screen.getByLabelText("Your question"), "How many ECTS?{Enter}");
    await screen.findByText("Sources");
    expect(calls.find((call) => call.path === "/chat/stream")!.body.language).toBe("en");
  });

  it("tema düğmesi koyu temayı açar ve hatırlar", async () => {
    mockApi();
    open();
    await userEvent.click(screen.getByRole("button", { name: "Koyu temaya geç" }));
    expect(document.documentElement).toHaveClass("dark");
    expect(localStorage.getItem("asistan.tema")).toBe("dark");
  });
});

describe("bölüm seçimi", () => {
  const scope = (calls: ReturnType<typeof mockApi>) => calls.findLast((call) => call.path === "/chat/stream")!.body.program_scope;

  it("varsayılan bölüm seçili gelir ve soruyla gider", async () => {
    const calls = mockApi();
    open();
    expect(screen.getByLabelText("Bölüm")).toHaveValue(site.defaultProgram);
    await ask("Staj kaç gün?");
    await screen.findByText("Kaynaklar");
    expect(scope(calls)).toBe(site.defaultProgram);
    expect(localStorage.getItem("asistan.bolum")).toBeNull();
  });

  it("öğrencinin seçimi sonraki soruya uygulanır ve sayfa yenilenince varsayılanın önüne geçer", async () => {
    const calls = mockApi();
    const page = open();
    await userEvent.selectOptions(screen.getByLabelText("Bölüm"), "Orman Mühendisliği");
    await ask("Staj kaç gün?");
    await screen.findByText("Kaynaklar");
    expect(scope(calls)).toBe("orman_muhendisligi");
    page.unmount();
    open();
    expect(screen.getByLabelText("Bölüm")).toHaveValue("orman_muhendisligi");
  });

  it("bölüm kaldırılabilir ve bu da hatırlanır", async () => {
    const calls = mockApi();
    const page = open();
    await userEvent.selectOptions(screen.getByLabelText("Bölüm"), "Bölüm seçmeden");
    await ask("Staj kaç gün?");
    await screen.findByText("Kaynaklar");
    expect(scope(calls)).toBeNull();
    page.unmount();
    open();
    expect(screen.getByLabelText("Bölüm")).toHaveValue("");
  });

  it("listeden kalkmış eski seçim yerine varsayılan gelir", () => {
    localStorage.setItem("asistan.bolum", "kapanan_bolum");
    mockApi();
    open();
    expect(screen.getByLabelText("Bölüm")).toHaveValue(site.defaultProgram);
  });
});

describe("cevap durumları", () => {
  it("kaynağı olan sabit cevapta (yönlendirme) belgeye dayanmıyor notu çıkmaz", async () => {
    const page = { ...SOURCE, baslik: "Psikolojik Danışma ve Rehberlik Birimi" };
    mockApi(() => new Response(streamOf(answerEvents("Lütfen 112'yi arayın.", [page], "sohbet").join(""))));
    open();
    await ask("zor bir mesaj");
    expect(await screen.findByRole("link", { name: /Rehberlik Birimi/ })).toBeInTheDocument();
    expect(screen.queryByText("Bu yanıt bir belgeye dayanmıyor.")).not.toBeInTheDocument();
  });

  it("tabloyu tablo olarak, kaynak etiketini düğme olarak gösterir", async () => {
    mockApi(respond("Süreler: [Kaynak 1]\n\n| Ders | Süre |\n|---|---|\n| BM399 | 25 iş günü |", [SOURCE]));
    open();
    await ask("Staj kaç gün?");
    expect(await screen.findByRole("cell", { name: "BM399" })).toBeInTheDocument();
    await userEvent.click(await screen.findByRole("button", { name: "Kaynak 1" }));
    expect(screen.getByRole("link", { name: /Yaz Okulu Yönergesi/ })).toHaveFocus();
  });

  it("belgede yanıt yoksa bunu açıkça söyler ve ilgisiz belge listelemez", async () => {
    mockApi(respond(NO_ANSWER, [SOURCE]));
    open();
    await ask("Yemekhane açık mı?");
    expect(await screen.findByText("Kaynak bulunamadı")).toBeInTheDocument();
    expect(screen.queryByText("Kaynaklar")).not.toBeInTheDocument();
  });

  it("selamlaşmada belgeye dayanmadığını belirtir", async () => {
    mockApi(respond("Merhaba, buradayim.", []));
    open();
    await ask("merhaba");
    expect(await screen.findByText("Bu yanıt bir belgeye dayanmıyor.")).toBeInTheDocument();
  });

  it("dakikalık sınır dolduysa bir dakika sonra denemesini söyler", async () => {
    mockApi(() => new Response(streamOf(answerEvents(BUSY, [SOURCE], "kota", "dakikalik").join(""))));
    open();
    await ask("Sınav ne zaman?");
    expect(await screen.findByText("Şu anda çok yoğunuz")).toBeInTheDocument();
    expect(screen.getByText(/bir dakika sonra yeniden deneyin/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Yaz Okulu Yönergesi/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Tekrar dene" })).toBeInTheDocument();
  });

  it("günlük kota dolduysa ne zaman denemesini söyler, yeniden dene göstermez", async () => {
    mockApi(() => new Response(streamOf(answerEvents(BUSY, [SOURCE], "kota", "gunluk").join(""))));
    open();
    await ask("Sınav ne zaman?");
    expect(await screen.findByText("Bugünlük hizmet veremiyoruz")).toBeInTheDocument();
    expect(screen.getByText(/Türkiye saatiyle 1[01]\.00 sonrasında/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Yaz Okulu Yönergesi/ })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Tekrar dene" })).not.toBeInTheDocument();
  });

  it("soru sınırında nedeni ve kalan süreyi söyler; süre bitince tekrar dene çıkar", async () => {
    let attempts = 0;
    mockApi(() => (++attempts === 1 ? limited("tarayici", "dakika", 28) : respond("Evet. [Kaynak 1]", [SOURCE])()));
    open();
    await ask("Sınav ne zaman?");
    expect(await screen.findByRole("alert")).toHaveTextContent("Kısa sürede çok soru sordunuz");
    expect(screen.getByText("28 saniye sonra yeniden sorabilirsiniz.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Tekrar dene" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Beğendim" })).not.toBeInTheDocument();

    const later = Date.now() + 29_000;
    const clock = vi.spyOn(Date, "now").mockImplementation(() => later);
    const retry = await screen.findByRole("button", { name: "Tekrar dene" }, { timeout: 3000 });
    clock.mockRestore();
    expect(screen.getByText("Artık yeniden sorabilirsiniz.")).toBeInTheDocument();
    await userEvent.click(retry);
    expect(await screen.findByText("Kaynaklar")).toBeInTheDocument();
  });

  it("aynı ağdan çok soru geldiyse suçu öğrenciye yüklemez", async () => {
    mockApi(() => limited("ag", "gun", 200 * 60));
    open();
    await ask("Sınav ne zaman?");
    expect(await screen.findByRole("alert")).toHaveTextContent("Bulunduğunuz ağdan çok soru geldi");
    expect(screen.getByText("3 saat 20 dakika sonra yeniden sorabilirsiniz.")).toBeInTheDocument();
  });

  it("yazı alanı 1000 karakterle sınırlıdır; yaklaşınca sayaç, dolunca açıklama çıkar", () => {
    open();
    const input = screen.getByLabelText("Sorunuz");
    expect(input).toHaveAttribute("maxlength", "1000");
    fireEvent.change(input, { target: { value: "a".repeat(899) } });
    expect(screen.queryByText(/karakter/)).not.toBeInTheDocument();
    fireEvent.change(input, { target: { value: "a".repeat(950) } });
    expect(screen.getByText("950/1000 karakter")).toBeInTheDocument();
    fireEvent.change(input, { target: { value: "a".repeat(1000) } });
    expect(screen.getByText("En çok 1000 karakter yazılabilir.")).toHaveAttribute("role", "status");
  });

  it("model kapalıysa uyarı, belgeler ve yeniden dene gösterir; beğeni istemez", async () => {
    mockApi(respond(BUSY, [SOURCE]));
    open();
    await ask("Sınav ne zaman?");
    expect(await screen.findByText("Şu anda yanıt yazılamıyor")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Yaz Okulu Yönergesi/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Tekrar dene" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Beğendim" })).not.toBeInTheDocument();
  });

  it("bağlantı hatasından sonra tekrar dene aynı soruyu gönderir", async () => {
    let attempts = 0;
    const chat = () => {
      if (++attempts === 1) throw new TypeError("Failed to fetch");
      return respond("Evet. [Kaynak 1]", [SOURCE])();
    };
    const calls = mockApi(chat);
    open();
    await ask("Kaç AKTS?");
    expect(await screen.findByRole("alert")).toHaveTextContent("Sunucuya ulaşılamadı");
    await userEvent.click(screen.getByRole("button", { name: "Tekrar dene" }));
    expect(await screen.findByText("Kaynaklar")).toBeInTheDocument();
    expect(calls.filter((call) => call.path === "/chat/stream").map((call) => call.body.query)).toEqual(["Kaç AKTS?", "Kaç AKTS?"]);
  });

  it("beklerken adımı gösterir, durdur düğmesi keser", async () => {
    mockApi(hanging([event("status", "x"), event("evidence", ["Yönetmelik A", "Yönetmelik B"])]));
    open();
    await ask("Kaç AKTS?");
    expect(await screen.findByText("2 belge inceleniyor")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Yanıtı durdur" }));
    expect(await screen.findByText("Yanıt durduruldu.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Gönder" })).toBeInTheDocument();
  });

  it("modelin yazdığı HTML çalışmaz, metin olarak kalır", async () => {
    mockApi(respond('Bak: <img src=x onerror="alert(1)"> [Kaynak 1]', [{ ...SOURCE, url: "javascript:alert(1)" }]));
    const { container } = open();
    await ask("Deneme sorusu");
    await screen.findByText("Kaynaklar");
    expect(container.querySelector(".answer img")).toBeNull();
    expect(container.querySelector('a[href^="javascript"]')).toBeNull();
  });
});

describe("kaynak alıntısı", () => {
  const QUOTED = {
    ...SOURCE,
    dayanaklar: [
      { kaynak_no: 1, madde: "5", alinti: "Yaz okulunda en çok 24 AKTS alınabilir." },
      { kaynak_no: 3, madde: "9", alinti: "Ücret ders başına alınır." },
    ],
  };

  it("kart açılınca madde, belgedeki cümle ve belge bağlantısı görünür", async () => {
    mockApi(respond("En çok 24 AKTS. [Kaynak 1] Ücret alınır. [Kaynak 3]", [QUOTED]));
    open();
    await ask("Kaç AKTS?");
    const card = await screen.findByRole("button", { name: /Yaz Okulu Yönergesi/ });
    expect(card).toHaveAttribute("aria-expanded", "false");
    expect(card).toHaveTextContent("Madde 5 · Madde 9");
    expect(screen.getByText(/en çok 24 AKTS alınabilir/)).not.toBeVisible();
    await userEvent.click(card);
    expect(screen.getByText(/en çok 24 AKTS alınabilir/)).toBeVisible();
    expect(screen.getByText(/en çok 24 AKTS alınabilir/)).toHaveAttribute("lang", "tr");
    const link = screen.getByRole("link", { name: /Belgeyi aç/ });
    expect(link).toHaveAttribute("href", SOURCE.url);
    expect(link).toHaveAttribute("target", "_blank");
    await userEvent.click(card);
    expect(screen.getByText(/en çok 24 AKTS alınabilir/)).not.toBeVisible();
  });

  it("cevaptaki numara kendi belgesinin kartını açar, açık kartı kapatmaz", async () => {
    mockApi(respond("En çok 24 AKTS. [Kaynak 1] Ücret alınır. [Kaynak 3]", [QUOTED]));
    open();
    await ask("Kaç AKTS?");
    const card = await screen.findByRole("button", { name: /Yaz Okulu Yönergesi/ });
    await userEvent.click(screen.getByRole("button", { name: "Kaynak 3" }));
    expect(card).toHaveFocus();
    expect(card).toHaveAttribute("aria-expanded", "true");
    await userEvent.click(screen.getByRole("button", { name: "Kaynak 1" }));
    expect(card).toHaveAttribute("aria-expanded", "true");
  });

  it("alıntı doğrulanamadıysa madde yazar, kart açılmaz, doğrudan belgeye gider", async () => {
    mockApi(respond("En çok 24 AKTS. [Kaynak 1]", [{ ...SOURCE, dayanaklar: [{ kaynak_no: 1, madde: "5", alinti: null }] }]));
    open();
    await ask("Kaç AKTS?");
    const link = await screen.findByRole("link", { name: /Yaz Okulu Yönergesi/ });
    expect(link).toHaveTextContent("Madde 5");
    expect(link).toHaveAttribute("href", SOURCE.url);
  });
});

describe("devam soruları ve iletişim", () => {
  const CONTACT = {
    birim: "Bilgisayar Mühendisliği Bölüm Sekreterliği",
    telefon: "0380 542 10 36",
    dahili: "4672",
    eposta: "mf@duzce.edu.tr",
    kaynak: "https://mf.duzce.edu.tr/sayfa/0213/ogrenci-sleri-hakk",
    kontrol: "2026-12-30",
  };
  const reply = (cevap: string, durum: string, extra: Record<string, unknown>) => () =>
    new Response(streamOf(answerEvents(cevap, [SOURCE], durum, undefined, extra).join("")));

  it("hazır soruya basınca sorulur; öneriler yalnız son cevapta durur", async () => {
    let turn = 0;
    const calls = mockApi(() => reply("Evet. [Kaynak 1]", "yanit", { oneriler: [++turn === 1 ? "Yaz okulu ücretli mi?" : "Kaç ders alınır?"] })());
    open();
    await ask("Kaç AKTS?");
    expect(await screen.findByRole("heading", { name: "Bunları da sorabilirsiniz" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Yaz okulu ücretli mi?" }));
    expect(await screen.findByRole("button", { name: "Kaç ders alınır?" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Yaz okulu ücretli mi?" })).not.toBeInTheDocument();
    const sent = calls.filter((call) => call.path === "/chat/stream");
    expect(sent.map((call) => call.body.query)).toEqual(["Kaç AKTS?", "Yaz okulu ücretli mi?"]);
    expect(sent[1]!.body.program_scope).toBe(sent[0]!.body.program_scope);
  });

  it("yanıt bulunamayınca yakın sorular ve bölümün iletişimi çıkar", async () => {
    mockApi(reply(NO_ANSWER, "kaynak_yok", { oneriler: ["Yaz okulu ücretli mi?"], iletisim: CONTACT }));
    open();
    await ask("Yemekhane açık mı?");
    expect(await screen.findByRole("heading", { name: "Şunlardan biri işinize yarayabilir" })).toBeInTheDocument();
    expect(screen.queryByText("Kaynaklar")).not.toBeInTheDocument();
    const card = within(screen.getByRole("region", { name: CONTACT.birim }));
    expect(card.getByRole("link", { name: "0380 542 10 36 (dahili 4672)" })).toHaveAttribute("href", "tel:+903805421036");
    expect(card.getByRole("link", { name: "mf@duzce.edu.tr" })).toHaveAttribute("href", "mailto:mf@duzce.edu.tr");
    expect(card.getByRole("link", { name: /Resmî sayfadan alındı/ })).toHaveAttribute("href", CONTACT.kaynak);
    expect(card.getByText(/30 Ara 2026 tarihinde kontrol edildi/)).toBeInTheDocument();
  });

  it("sayfada yazmayan telefon için satır çıkmaz; yakın soru yoksa eski açıklama kalır", async () => {
    mockApi(reply(NO_ANSWER, "kaynak_yok", { oneriler: [], iletisim: { ...CONTACT, telefon: null, dahili: null } }));
    const { container } = open();
    await ask("Yemekhane açık mı?");
    expect(await screen.findByText("Kaynak bulunamadı")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "mf@duzce.edu.tr" })).toBeInTheDocument();
    expect(container.querySelector('a[href^="tel:"]')).toBeNull();
  });

  it("alanlar gelmeden kaydedilmiş eski sohbet aynen açılır", async () => {
    mockApi();
    const old = (id: string, kind: string, sources: unknown[]) => ({
      id, role: "assistant", text: "Eski yanıt [Kaynak 1]", sources, kind, createdAt: 1, language: "tr", program: "", status: "done",
    });
    const messages = [
      { id: "u1", role: "user", text: "Eski soru?", createdAt: 1 },
      old("a1", "answer", [{ title: "Eski Yönerge", url: "https://content.duzce.edu.tr/file/9", number: 1 }]),
      { id: "u2", role: "user", text: "Bulunamayan?", createdAt: 1 },
      old("a2", "noSource", []),
    ];
    localStorage.setItem("asistan.sohbetler", JSON.stringify([{ id: "e", title: "Eski soru?", updatedAt: Date.now(), messages }]));
    open();
    await userEvent.click(screen.getAllByRole("button", { name: "Eski soru?" })[0]!);
    expect(await screen.findByRole("link", { name: /Eski Yönerge/ })).toHaveAttribute("href", "https://content.duzce.edu.tr/file/9");
    expect(screen.getByText("Kaynak bulunamadı")).toBeInTheDocument();
    expect(screen.queryByText("Bunları da sorabilirsiniz")).not.toBeInTheDocument();
  });
});

describe("geri bildirim ve geçmiş", () => {
  it("neden seçmeden de gönderilir", async () => {
    const calls = mockApi();
    open();
    await ask("Kaç AKTS?");
    await userEvent.click(await screen.findByRole("button", { name: "Beğenmedim" }));
    const form = screen.getByRole("group", { name: "Sorun neydi?" }).closest("form")!;
    await userEvent.click(within(form).getByRole("button", { name: "Gönder" }));
    expect(await screen.findByText(/geri bildiriminiz kaydedildi/)).toBeInTheDocument();
    expect(calls.at(-1)!.body).toMatchObject({ rating: "down", user_reason: "", note: "" });
  });

  it("beğenmedim nedenini ve not sorar, gönderince teşekkür eder ve düğmeler kapanır", async () => {
    const calls = mockApi();
    open();
    await ask("Kaç AKTS?");
    await userEvent.click(await screen.findByRole("button", { name: "Beğenmedim" }));
    const form = screen.getByRole("group", { name: "Sorun neydi?" }).closest("form")!;
    expect(within(form).getAllByRole("radio").map((radio) => radio.closest("label")!.textContent)).toEqual(["Yanlış", "Eksik", "Eski bilgi"]);
    await userEvent.click(within(form).getByLabelText("Eski bilgi"));
    await userEvent.type(within(form).getByRole("textbox"), "Tarih yok");
    await userEvent.click(within(form).getByRole("button", { name: "Gönder" }));
    expect(await screen.findByText(/geri bildiriminiz kaydedildi/)).toBeInTheDocument();
    expect(calls.at(-1)!.body).toMatchObject({ rating: "down", user_reason: "eski", note: "Tarih yok" });
    expect(screen.getByRole("button", { name: "Beğendim" })).toBeDisabled();
  });

  it("silinen sohbet geri alınabilir", async () => {
    mockApi();
    open();
    await ask("Kaç AKTS?");
    await screen.findByText("Kaynaklar");
    await userEvent.click(screen.getByRole("button", { name: "Sohbeti sil: Kaç AKTS?" }));
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(site.welcome.title.tr);
    expect(screen.queryByText("Kaç AKTS?")).not.toBeInTheDocument();
    const undo = screen.getByRole("button", { name: "Geri al" });
    expect(undo).toHaveFocus();
    await userEvent.click(undo);
    expect(await screen.findByText("Kaynaklar")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Kaç AKTS?" })).toBeInTheDocument();
    expect(screen.queryByText("Sohbet silindi")).not.toBeInTheDocument();
  });

  it("bölüm değişince sohbette bunu söyler", async () => {
    mockApi();
    open();
    await ask("Staj kaç gün?");
    await screen.findByText("Kaynaklar");
    expect(screen.queryByText(/Yanıtlar artık/)).not.toBeInTheDocument();
    await userEvent.selectOptions(screen.getByLabelText("Bölüm"), "Makine Mühendisliği");
    expect(screen.getByText("Yanıtlar artık Makine Mühendisliği bölümüne göre.")).toBeInTheDocument();
    await ask("Peki rapor?");
    await waitFor(() => expect(screen.getAllByText("Kaynaklar")).toHaveLength(2));
    expect(screen.getAllByText("Yanıtlar artık Makine Mühendisliği bölümüne göre.")).toHaveLength(1);
  });

  it("sohbetleri tarihe göre gruplar", () => {
    const now = new Date(2026, 11, 24, 12).getTime();
    const at = (days: number) => ({ id: String(days), title: "", messages: [], updatedAt: now - days * 86_400_000 });
    expect(groupByAge([at(0), at(1), at(3), at(30)], now).map(([label, items]) => [label, items.length])).toEqual([
      ["history.today", 1],
      ["history.yesterday", 1],
      ["history.week", 1],
      ["history.older", 1],
    ]);
  });
});
