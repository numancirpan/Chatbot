import { AssistantRuntimeProvider, useExternalStoreRuntime, type AppendMessage, type ThreadMessageLike } from "@assistant-ui/react";
import { createContext, use, useMemo, useSyncExternalStore, type ReactNode } from "react";
import type { ChatMessage, ChatState, ChatStore } from "@/chat/store";
import { useI18n } from "@/i18n";
import { useProgram } from "@/lib/program";
import { displayText, linkCitations } from "@/lib/answer";

const ChatContext = createContext<(ChatState & { store: ChatStore }) | null>(null);

export function useChat() {
  const context = use(ChatContext);
  if (!context) throw new Error("useChat, ChatProvider içinde kullanılmalı");
  return context;
}

/** Depodaki mesajı assistant-ui'ın beklediği biçime çevirir; aslı metadata.custom.source içinde kalır. */
function toThreadMessage(message: ChatMessage): ThreadMessageLike {
  const base = { id: message.id, createdAt: new Date(message.createdAt), metadata: { custom: { source: message } } };
  if (message.role === "user") return { ...base, role: "user", content: message.text };
  const text = linkCitations(displayText(message.text));
  return {
    ...base,
    role: "assistant",
    content: text ? [{ type: "text", text }] : [],
    status:
      message.status === "running"
        ? { type: "running" }
        : message.status === "done"
          ? { type: "complete", reason: "stop" }
          : { type: "incomplete", reason: message.status === "stopped" ? "cancelled" : "error" },
  };
}

const textOf = (message: AppendMessage) => message.content.map((part) => (part.type === "text" ? part.text : "")).join("");

/** assistant-ui ile depo arasındaki köprü: gönder, durdur ve yeniden üret düğmeleri buraya bağlanır. */
function Runtime({ children }: { children: ReactNode }) {
  const { store, active } = useChat();
  const { language } = useI18n();
  const { program } = useProgram();
  const last = active.messages.at(-1);
  const runtime = useExternalStoreRuntime<ChatMessage>({
    messages: active.messages,
    convertMessage: toThreadMessage,
    isRunning: last?.role === "assistant" && last.status === "running",
    onNew: (message) => store.send(textOf(message), language, program),
    onReload: () => store.regenerate(language, program),
    onCancel: async () => store.stop(),
  });
  return <AssistantRuntimeProvider runtime={runtime}>{children}</AssistantRuntimeProvider>;
}

export function ChatProvider({ store, children }: { store: ChatStore; children: ReactNode }) {
  const state = useSyncExternalStore(store.subscribe, store.getState);
  const value = useMemo(() => ({ ...state, store }), [state, store]);
  return (
    <ChatContext value={value}>
      {/* Her sohbet kendi yazı alanı ve kaydırma konumuyla baştan kurulur. */}
      <Runtime key={state.active.id}>{children}</Runtime>
    </ChatContext>
  );
}
