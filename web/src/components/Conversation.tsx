import { ThreadPrimitive } from "@assistant-ui/react";
import { ArrowDownIcon } from "lucide-react";
import { useState, type ReactNode } from "react";
import { useChat } from "@/chat/ChatProvider";
import type { ChatMessage } from "@/chat/store";
import { ThreadRuntime } from "@/chat/ThreadRuntime";
import { BuildingIcon } from "@/components/Building";
import { AnswerMessage, UserMessage } from "@/components/Messages";
import { buttonVariants } from "@/components/ui/button";
import { site } from "@/config/site";
import { useI18n } from "@/i18n";
import { useProgram } from "@/lib/program";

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

/** Yeni gelen mesaj alttan belirir; eski sohbet açılınca mesajlar yerinde durur. */
function Fresh({ createdAt, children }: { createdAt: number; children: ReactNode }) {
  const [fresh] = useState(() => Date.now() - createdAt < 1000);
  return <div className={fresh ? "rise" : undefined}>{children}</div>;
}

/** Yanıtların hangi bölüme göre verildiği. Mesajlarda bölüm zaten kayıtlı; kayıt biçimi değişmez. */
function ProgramNote({ program }: { program: string }) {
  const { t, pick } = useI18n();
  const label = site.programs.find((item) => item.value === program)?.label;
  if (!label) return null; // listeden kalkmış eski bölüm
  return (
    <p className="text-center text-sm text-muted-foreground">
      {program ? t("program.moved", { program: pick(label) }) : t("program.movedNone")}
    </p>
  );
}

/** Bölümü öncekinden farklı olan ilk cevabın sorusundan önce not gösterilir. */
function movedBefore(messages: ChatMessage[], index: number): string | null {
  const next = messages[index + 1];
  const previous = messages.slice(0, index).findLast((item) => item.role === "assistant");
  if (messages[index]?.role !== "user" || next?.role !== "assistant" || previous?.role !== "assistant") return null;
  return previous.program !== undefined && next.program !== undefined && previous.program !== next.program ? next.program : null;
}

/** Sohbetin mesajları. Yazı alanı burada değil: ekran değişirken yerinde kalması gerekir (ChatScreen). */
export function Conversation() {
  const { t } = useI18n();
  const { active } = useChat();
  const { program } = useProgram();
  const { messages } = active;
  const last = messages.at(-1);
  const pending = last?.role === "assistant" && last.status !== "running" && last.program !== undefined && last.program !== program;

  return (
    // Her sohbet kendi kaydırma konumuyla baştan kurulur.
    <ThreadRuntime key={active.id}>
      <ThreadPrimitive.Root data-log className="group/log relative flex min-h-0 w-full flex-1 flex-col">
        <h1 className="sr-only">{active.title}</h1>
        <Announcer />
        {/* relative: görünmez etiketler ve seçenek düğmeleri mesajlarla birlikte kaysın, ekranın dışına taşmasın. */}
        <ThreadPrimitive.Viewport className="relative min-h-0 flex-1 overflow-y-auto overscroll-contain">
          <div className="mx-auto max-w-180 space-y-5 px-4 py-5">
            <ThreadPrimitive.Messages>
              {({ message }) => {
                const source = message.metadata.custom.source as ChatMessage;
                const index = messages.findIndex((item) => item.id === source.id);
                if (source.role === "user") {
                  const moved = movedBefore(messages, index);
                  return (
                    <Fresh createdAt={source.createdAt}>
                      {moved === null ? null : (
                        <div className="pb-5">
                          <ProgramNote program={moved} />
                        </div>
                      )}
                      <UserMessage />
                    </Fresh>
                  );
                }
                const state = source.status === "error" ? "error" : source.status === "running" && !source.text ? "searching" : "idle";
                return (
                  <div className="grid grid-cols-[auto_minmax(0,1fr)] gap-3">
                    <div data-avatar>
                      <BuildingIcon state={state} />
                    </div>
                    <div className="pt-1.5">
                      <AnswerMessage message={source} isLast={source.id === last?.id} />
                    </div>
                  </div>
                );
              }}
            </ThreadPrimitive.Messages>
            {pending ? <ProgramNote program={program} /> : null}
          </div>
        </ThreadPrimitive.Viewport>
        {/* Beğenmeme formu açıkken gizlenir: telefonda formun düğmelerinin üstüne biniyordu. */}
        <ThreadPrimitive.ScrollToBottom
          aria-label={t("thread.toBottom")}
          className={buttonVariants({
            variant: "outline",
            size: "icon",
            className: "absolute bottom-2 left-1/2 -translate-x-1/2 rounded-full shadow-md group-has-[form]/log:invisible disabled:invisible",
          })}
        >
          <ArrowDownIcon />
        </ThreadPrimitive.ScrollToBottom>
      </ThreadPrimitive.Root>
    </ThreadRuntime>
  );
}
