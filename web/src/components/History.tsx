import { PlusIcon, Trash2Icon } from "lucide-react";
import { useChat } from "@/chat/ChatProvider";
import type { ChatSession } from "@/chat/store";
import { Logo } from "@/components/Logo";
import { ConfirmDialog } from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { site } from "@/config/site";
import { useI18n } from "@/i18n";
import type { StringKey } from "@/i18n/strings";
import { cn } from "@/lib/utils";

const DAY = 86_400_000;

/** Sohbetleri bugün, son 7 gün ve daha eski diye ayırır; boş gruplar listelenmez. */
export function groupByAge(sessions: ChatSession[], now = Date.now()): [StringKey, ChatSession[]][] {
  const midnight = new Date(now).setHours(0, 0, 0, 0);
  const groups: [StringKey, ChatSession[]][] = [
    ["history.today", sessions.filter((item) => item.updatedAt >= midnight)],
    ["history.week", sessions.filter((item) => item.updatedAt < midnight && item.updatedAt >= midnight - 6 * DAY)],
    ["history.older", sessions.filter((item) => item.updatedAt < midnight - 6 * DAY)],
  ];
  return groups.filter(([, items]) => items.length);
}

/** Üniversite adı, yeni sohbet düğmesi ve geçmiş. Masaüstünde kenar çubuğu, mobilde açılır panel. */
export function History({ onNavigate }: { onNavigate?: () => void }) {
  const { t, pick } = useI18n();
  const { store, sessions, active } = useChat();
  const go = (action: () => void) => () => {
    action();
    onNavigate?.();
  };

  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-4 px-4 py-5">
      <div className="flex items-center gap-3 pr-10 md:pr-0">
        <Logo className="size-11 text-muted-foreground" />
        <div className="min-w-0 leading-tight">
          <p className="font-heading font-bold">{pick(site.university)}</p>
          <p className="text-sm text-muted-foreground">{pick(site.assistantName)}</p>
        </div>
      </div>
      <Button size="lg" onClick={go(store.newChat)}>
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
                    className={cn("flex items-center rounded-xl hover:bg-user-bubble/60", current && "bg-user-bubble hover:bg-user-bubble")}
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
                    <ConfirmDialog
                      trigger={
                        <Button variant="ghost" size="icon" aria-label={t("history.delete", { title: session.title })}>
                          <Trash2Icon className="size-4.5!" />
                        </Button>
                      }
                      title={t("delete.title")}
                      body={t("delete.body", { title: session.title })}
                      cancel={t("delete.cancel")}
                      confirm={t("delete.confirm")}
                      onConfirm={() => store.remove(session.id)}
                    />
                  </li>
                );
              })}
            </ul>
          </section>
        ))}
      </nav>
      <p className="px-3 text-[0.8125rem] leading-snug text-muted-foreground">{t("history.local")}</p>
    </div>
  );
}
