import { AssistantRuntimeProvider, useExternalStoreRuntime, type ThreadMessageLike } from "@assistant-ui/react";
import type { ReactNode } from "react";
import { useChat } from "@/chat/ChatProvider";
import type { ChatMessage } from "@/chat/store";
import { useI18n } from "@/i18n";
import { displayText } from "@/lib/answer";
import { useProgram } from "@/lib/program";

/** Depodaki mesajı assistant-ui'ın beklediği biçime çevirir; aslı metadata.custom.source içinde kalır. */
function toThreadMessage(message: ChatMessage): ThreadMessageLike {
  const base = { id: message.id, createdAt: new Date(message.createdAt), metadata: { custom: { source: message } } };
  if (message.role === "user") return { ...base, role: "user", content: message.text };
  const text = displayText(message.text);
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

/** assistant-ui ile depo arasındaki köprü: mesaj listesi ve yeniden üret düğmesi buraya bağlanır. */
export function ThreadRuntime({ children }: { children: ReactNode }) {
  const { store, active } = useChat();
  const { language } = useI18n();
  const { program } = useProgram();
  const last = active.messages.at(-1);
  const runtime = useExternalStoreRuntime<ChatMessage>({
    messages: active.messages,
    convertMessage: toThreadMessage,
    isRunning: last?.role === "assistant" && last.status === "running",
    onNew: async () => undefined, // sorular Composer'dan doğrudan depoya gider
    onReload: () => store.regenerate(language, program),
  });
  return <AssistantRuntimeProvider runtime={runtime}>{children}</AssistantRuntimeProvider>;
}
