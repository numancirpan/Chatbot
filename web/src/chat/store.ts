import type { Language } from "@/config/site";
import type { AnswerKind } from "@/lib/answer";
import { ApiError, resetMemory, sendFeedback, streamChat, type Source } from "@/lib/api";
import type { QuestionLimit } from "@/lib/question-limit";
import { readItem, writeItem } from "@/lib/storage";
import { createId } from "@/lib/utils";

// Sohbetlerin tek sahibi. React'ten bağımsızdır: akış, kullanıcı başka sohbete geçse de sürer.
// Kayıtlar yalnızca bu tarayıcıda (localStorage) durur.

export interface UserMessage {
  id: string;
  role: "user";
  text: string;
  createdAt: number;
}

export interface AssistantMessage {
  id: string;
  role: "assistant";
  text: string;
  sources: Source[];
  /** Cevap tamamlanınca bellidir. */
  kind?: AnswerKind;
  createdAt: number;
  language: Language;
  /** Soru sorulurken seçili olan bölüm. */
  program: string;
  /** limited: soru sınırı doldu, soru sunucuya alınmadı. */
  status: "running" | "done" | "stopped" | "error" | "limited";
  /** Beklerken gösterilen adım; yalnızca status "running" iken anlamlı. */
  stage?: { step: "search" } | { step: "read"; titles: string[] } | { step: "write" };
  error?: ApiError["kind"];
  /** Yalnızca status "limited" iken. */
  limit?: QuestionLimit;
  feedback?: "up" | "down";
}

export type ChatMessage = UserMessage | AssistantMessage;

export interface ChatSession {
  id: string;
  title: string;
  messages: ChatMessage[];
  updatedAt: number;
}

export interface ChatState {
  /** Mesajı olan sohbetler, en yenisi başta. */
  sessions: ChatSession[];
  active: ChatSession;
}

const STORAGE_KEY = "sohbetler";
const MAX_SAVED = 50;

const emptySession = (): ChatSession => ({ id: createId(), title: "", messages: [], updatedAt: Date.now() });

function load(): ChatSession[] {
  try {
    const saved: unknown = JSON.parse(readItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(saved) ? (saved as ChatSession[]).filter((item) => item?.id && item.messages?.length) : [];
  } catch {
    return [];
  }
}

function save(sessions: ChatSession[]): void {
  const plain = sessions.slice(0, MAX_SAVED).map((session) => ({
    ...session,
    // Sayfa yenilenirse yarım kalan cevap sonsuza dek "yazılıyor" görünmesin.
    messages: session.messages.map((message) =>
      message.role === "assistant" && message.status === "running" ? { ...message, status: "stopped", stage: undefined } : message,
    ),
  }));
  writeItem(STORAGE_KEY, JSON.stringify(plain));
}

/**
 * Sunucu, sohbetin hafızasında ilk bölümü tutar ve bölüm kaldırılınca bile ona döner. Bölüm başına ayrı
 * oturum açılınca seçim hemen geçerli olur ve bir bölümün cevapları ötekine karışmaz.
 */
const serverSession = (sessionId: string, program: string) => `${sessionId}.${program || "genel"}`;

export function createChatStore() {
  let sessions = load();
  let active = emptySession();
  let state: ChatState = { sessions, active };
  const listeners = new Set<() => void>();
  const running = new Map<string, AbortController>();

  function publish(persist: boolean) {
    state = { sessions, active };
    if (persist) save(sessions);
    listeners.forEach((listener) => listener());
  }

  function update(sessionId: string, change: (session: ChatSession) => ChatSession, persist = true) {
    if (active.id === sessionId) active = change(active);
    sessions = sessions.map((item) => (item.id === sessionId ? (active.id === sessionId ? active : change(item)) : item));
    publish(persist);
  }

  function patchAnswer(sessionId: string, messageId: string, patch: Partial<AssistantMessage>, persist = true) {
    update(
      sessionId,
      (session) => ({
        ...session,
        messages: session.messages.map((item) => (item.id === messageId && item.role === "assistant" ? { ...item, ...patch } : item)),
      }),
      persist,
    );
  }

  /** forget: sormadan önce sunucunun bu sohbet için tuttuğu hafıza silinir. */
  async function run(sessionId: string, query: string, language: Language, program: string, forget = false) {
    const id = createId();
    const controller = new AbortController();
    running.set(sessionId, controller);
    const answer: AssistantMessage = {
      id,
      role: "assistant",
      text: "",
      sources: [],
      createdAt: Date.now(),
      language,
      program,
      status: "running",
      stage: { step: "search" },
    };
    update(sessionId, (session) => ({ ...session, messages: [...session.messages, answer], updatedAt: Date.now() }));

    let text = "";
    let reading = false;
    try {
      // Silinemezse soru yine de sorulur; hafıza yalnızca yanıtın niteliğini etkiler.
      if (forget) await resetMemory(serverSession(sessionId, program), controller.signal).catch(() => undefined);
      controller.signal.throwIfAborted();
      const result = await streamChat(
        { query, sessionId: serverSession(sessionId, program), programScope: program, language, signal: controller.signal },
        {
          onEvidence: (titles) => {
            reading = true;
            patchAnswer(sessionId, id, { stage: { step: "read", titles } }, false);
          },
          // Belgeler geldikten sonraki durum olayı, modelin yazmaya başladığı andır.
          onStatus: () => reading && patchAnswer(sessionId, id, { stage: { step: "write" } }, false),
          onToken: (token) => {
            text += token;
            patchAnswer(sessionId, id, { text }, false);
          },
        },
      );
      patchAnswer(sessionId, id, { text: result.text, sources: result.sources, kind: result.kind, status: "done", stage: undefined });
    } catch (error) {
      if (controller.signal.aborted) patchAnswer(sessionId, id, { status: "stopped", stage: undefined });
      else if (error instanceof ApiError && error.limit) patchAnswer(sessionId, id, { status: "limited", stage: undefined, limit: error.limit });
      else patchAnswer(sessionId, id, { status: "error", stage: undefined, error: error instanceof ApiError ? error.kind : "server" });
    } finally {
      if (running.get(sessionId) === controller) running.delete(sessionId);
    }
  }

  return {
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
    getState: () => state,

    /** Yeni soru. Bu sohbette bir cevap yazılırken ya da soru sunucunun alt sınırından kısaysa gönderilmez. */
    async send(input: string, language: Language, program: string) {
      const text = input.trim();
      const { id } = active;
      if (text.length < 2 || running.has(id)) return;
      const message: UserMessage = { id: createId(), role: "user", text, createdAt: Date.now() };
      const title = active.title || text.replace(/\s+/g, " ").slice(0, 60);
      active = { ...active, title, messages: [...active.messages, message], updatedAt: Date.now() };
      sessions = [active, ...sessions.filter((item) => item.id !== id)];
      await run(id, text, language, program);
    },

    /**
     * Son cevabı atıp aynı soruyu yeniden gönderir. API'de ayrı bir uç yok; sunucu bunu yeni soru sayar ve
     * beğenilmeyen cevabı modele geçmiş olarak gösterir. Sohbetin ilk sorusunda hafıza bu yüzden silinir.
     * Sonraki sorularda silinmez: "peki yaz okulunda?" gibi sorular önceki mesajlara dayanır.
     */
    async regenerate(language: Language, program: string) {
      const { id, messages } = active;
      const index = messages.findLastIndex((item) => item.role === "user");
      const question = messages[index];
      if (!question || running.has(id)) return;
      const first = !messages.slice(0, index).some((item) => item.role === "assistant" && item.program === program);
      update(id, (session) => ({ ...session, messages: session.messages.slice(0, index + 1) }), false);
      await run(id, question.text, language, program, first);
    },

    stop() {
      running.get(active.id)?.abort();
    },

    newChat() {
      if (!active.messages.length) return;
      active = emptySession();
      publish(false);
    },

    open(sessionId: string) {
      const session = sessions.find((item) => item.id === sessionId);
      if (!session) return;
      active = session;
      publish(false);
    },

    remove(sessionId: string) {
      running.get(sessionId)?.abort();
      const messages = sessions.find((item) => item.id === sessionId)?.messages ?? [];
      const programs = new Set(messages.flatMap((item) => (item.role === "assistant" ? [item.program ?? ""] : [])));
      sessions = sessions.filter((item) => item.id !== sessionId);
      if (active.id === sessionId) active = emptySession();
      publish(true);
      // Sunucudaki kısa hafıza da silinsin; ulaşılamazsa zaten kendiliğinden düşer.
      for (const program of programs) void resetMemory(serverSession(sessionId, program)).catch(() => undefined);
    },

    /** Başarısızsa hata fırlatır; düğme "gönderilemedi" der. */
    async rate(messageId: string, rating: "up" | "down", note = "") {
      const { id, messages } = active;
      const index = messages.findIndex((item) => item.id === messageId);
      const answer = messages[index];
      const question = messages.slice(0, index).findLast((item) => item.role === "user");
      if (answer?.role !== "assistant" || !question) return;
      const sources = answer.sources.map((source) => source.url).filter(Boolean);
      await sendFeedback({ rating, query: question.text, answer: answer.text, note, sources, language: answer.language });
      patchAnswer(id, messageId, { feedback: rating });
    },
  };
}

export type ChatStore = ReturnType<typeof createChatStore>;
