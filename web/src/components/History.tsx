import { PlusIcon, Trash2Icon } from "lucide-react";
import { useCallback, useLayoutEffect, useRef } from "react";
import { useChat } from "@/chat/ChatProvider";
import type { ChatSession } from "@/chat/store";
import { Logo } from "@/components/Logo";
import { Button } from "@/components/ui/button";
import { site } from "@/config/site";
import { useI18n } from "@/i18n";
import type { StringKey } from "@/i18n/strings";
import { cn } from "@/lib/utils";

const DAY = 86_400_000;

/** Sohbetleri bugün, dün, son 7 gün ve daha eski diye ayırır; boş gruplar listelenmez. */
export function groupByAge(sessions: ChatSession[], now = Date.now()): [StringKey, ChatSession[]][] {
  const midnight = new Date(now).setHours(0, 0, 0, 0);
  const groups: [StringKey, ChatSession[]][] = [
    ["history.today", sessions.filter((item) => item.updatedAt >= midnight)],
    ["history.yesterday", sessions.filter((item) => item.updatedAt < midnight && item.updatedAt >= midnight - DAY)],
    ["history.week", sessions.filter((item) => item.updatedAt < midnight - DAY && item.updatedAt >= midnight - 6 * DAY)],
    ["history.older", sessions.filter((item) => item.updatedAt < midnight - 6 * DAY)],
  ];
  return groups.filter(([, items]) => items.length);
}

/** Silinen sohbeti geri getiren çubuk. Süresi dolunca kendiliğinden kapanır (store.ts). */
function UndoBar({ onGone }: { onGone: () => void }) {
  const { t } = useI18n();
  const { store } = useChat();
  const button = useRef<HTMLButtonElement>(null);
  // Sil düğmesi satırıyla birlikte kaybolur; klavyeyle gezen kişi yerini kaybetmesin diye odak buraya geçer.
  useLayoutEffect(() => {
    const element = button.current!;
    element.focus({ preventScroll: true });
    return () => void (document.activeElement === element && onGone());
  }, [onGone]);
  return (
    <div className="rise flex min-h-11 items-center justify-between gap-2 rounded-xl bg-foreground px-3.5 text-[0.9375rem] text-background">
      {t("history.deleted")}
      <button ref={button} type="button" onClick={store.undoRemove} className="min-h-11 px-1 font-semibold underline underline-offset-3">
        {t("history.undo")}
      </button>
    </div>
  );
}

/** Üniversite adı, yeni sohbet düğmesi ve geçmiş. Masaüstünde gizlenebilen yan panel, telefonda açılır panel. */
export function History({ onNavigate }: { onNavigate?: () => void }) {
  const { t, pick } = useI18n();
  const { store, sessions, active, removed } = useChat();
  const newChat = useRef<HTMLButtonElement>(null);
  const focusNewChat = useCallback(() => newChat.current?.focus({ preventScroll: true }), []);
  const go = (action: () => void) => () => {
    action();
    onNavigate?.();
  };

  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-4 px-4 py-5">
      <div className="flex items-center gap-3 pr-10 md:pr-0">
        <Logo className="size-11" />
        <div className="min-w-0 leading-tight">
          <p className="font-heading font-bold">{pick(site.university)}</p>
          <p className="text-sm text-muted-foreground">{pick(site.assistantName)}</p>
        </div>
      </div>
      <Button ref={newChat} size="lg" onClick={go(store.newChat)}>
        <PlusIcon />
        {t("chat.new")}
      </Button>
      <nav aria-label={t("nav.title")} className="-mx-1 min-h-0 flex-1 overflow-y-auto px-1">
        {sessions.length === 0 ? <p className="px-3 text-sm text-muted-foreground">{t("history.empty")}</p> : null}
        {groupByAge(sessions).map(([label, items]) => (
          <section key={label} className="mb-4">
            <h2 className="px-3 pb-1 font-sans text-sm font-semibold text-muted-foreground">{t(label)}</h2>
            <ul className="space-y-0.5">
              {items.map((session) => {
                const current = session.id === active.id;
                return (
                  <li
                    key={session.id}
                    className={cn("group flex items-center rounded-xl hover:bg-user-bubble/60", current && "bg-user-bubble hover:bg-user-bubble")}
                  >
                    <button
                      type="button"
                      onClick={go(() => store.open(session.id))}
                      aria-current={current ? "page" : undefined}
                      title={session.title}
                      className={cn("h-11 min-w-0 flex-1 truncate rounded-xl pl-3 text-left text-[0.9375rem]", current && "font-semibold")}
                    >
                      {session.title}
                    </button>
                    {/* Fareyle satırın üstüne gelince görünür; dokunmatikte hep görünür. */}
                    <Button
                      variant="ghost"
                      size="icon"
                      onClick={() => store.remove(session.id)}
                      aria-label={t("history.delete", { title: session.title })}
                      className="opacity-0 group-focus-within:opacity-100 group-hover:opacity-100 [@media(hover:none)]:opacity-100"
                    >
                      <Trash2Icon className="size-4.5!" />
                    </Button>
                  </li>
                );
              })}
            </ul>
          </section>
        ))}
      </nav>
      <div role="status" className="empty:hidden">
        {removed ? <UndoBar key={removed.id} onGone={focusNewChat} /> : null}
      </div>
      <p className="px-3 text-[0.8125rem] leading-snug text-muted-foreground">{t("history.local")}</p>
    </div>
  );
}
