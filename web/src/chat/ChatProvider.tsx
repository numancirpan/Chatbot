import { createContext, use, useMemo, useSyncExternalStore, type ReactNode } from "react";
import type { ChatState, ChatStore } from "@/chat/store";

const ChatContext = createContext<(ChatState & { store: ChatStore }) | null>(null);

export function useChat() {
  const context = use(ChatContext);
  if (!context) throw new Error("useChat, ChatProvider içinde kullanılmalı");
  return context;
}

export function ChatProvider({ store, children }: { store: ChatStore; children: ReactNode }) {
  const state = useSyncExternalStore(store.subscribe, store.getState);
  const value = useMemo(() => ({ ...state, store }), [state, store]);
  return <ChatContext value={value}>{children}</ChatContext>;
}
