import { ThreadPrimitive } from "@assistant-ui/react";
import { ArrowDownIcon } from "lucide-react";
import { useChat } from "@/chat/ChatProvider";
import type { ChatMessage } from "@/chat/store";
import { Composer, ComposerNote } from "@/components/Composer";
import { Header } from "@/components/Header";
import { AnswerMessage, UserMessage } from "@/components/Messages";
import { buttonVariants } from "@/components/ui/button";
import { useI18n } from "@/i18n";

/** Ekran okuyucuya cevabın her kelimesini değil, yalnızca adımları ve bittiğini duyurur. */
function Announcer() {
  const { t } = useI18n();
  const last = useChat().active.messages.at(-1);
  const text =
    last?.role !== "assistant"
      ? ""
      : last.status === "running"
        ? t(last.text ? "stage.write" : "stage.search")
        : last.status === "done"
          ? t("stage.done")
          : "";
  return (
    <p role="status" className="sr-only">
      {text}
    </p>
  );
}

export function Conversation() {
  const { t } = useI18n();
  const { active } = useChat();
  const lastId = active.messages.at(-1)?.id;
  return (
    <ThreadPrimitive.Root className="flex h-full min-h-0 flex-col">
      <Header onHero={false} />
      <main className="flex min-h-0 flex-1 flex-col">
        <h1 className="sr-only">{active.title}</h1>
        <Announcer />
        <ThreadPrimitive.Viewport className="min-h-0 flex-1 overflow-y-auto">
          <div className="mx-auto max-w-190 space-y-5 px-4.5 py-4.5 md:px-6">
            <ThreadPrimitive.Messages>
              {({ message }) => {
                const source = message.metadata.custom.source as ChatMessage;
                return source.role === "user" ? <UserMessage /> : <AnswerMessage message={source} isLast={source.id === lastId} />;
              }}
            </ThreadPrimitive.Messages>
          </div>
        </ThreadPrimitive.Viewport>
        <div className="relative mx-auto w-full max-w-190 shrink-0 space-y-2 px-3.5 pt-2.5 pb-[max(0.875rem,env(safe-area-inset-bottom))] md:px-6">
          <ThreadPrimitive.ScrollToBottom
            aria-label={t("thread.toBottom")}
            className={buttonVariants({
              variant: "outline",
              size: "icon",
              className: "absolute -top-12 left-1/2 -translate-x-1/2 rounded-full shadow-md disabled:invisible",
            })}
          >
            <ArrowDownIcon />
          </ThreadPrimitive.ScrollToBottom>
          <Composer />
          <ComposerNote />
        </div>
      </main>
    </ThreadPrimitive.Root>
  );
}
