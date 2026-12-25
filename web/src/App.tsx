import { useState } from "react";
import { ChatProvider, useChat } from "@/chat/ChatProvider";
import { createChatStore } from "@/chat/store";
import { Conversation } from "@/components/Conversation";
import { History } from "@/components/History";
import { OfflineBanner } from "@/components/OfflineBanner";
import { Welcome } from "@/components/Welcome";
import { site } from "@/config/site";
import { useI18n } from "@/i18n";

function Shell() {
  const { t } = useI18n();
  const { active } = useChat();
  return (
    <div className="flex h-dvh">
      <a
        href="#soru"
        className="sr-only z-50 rounded-xl bg-primary px-4 py-3 font-semibold text-primary-foreground focus:not-sr-only focus:fixed focus:top-2 focus:left-2"
      >
        {t("nav.skip")}
      </a>
      <aside className="flex w-72 shrink-0 border-r bg-sidebar max-md:hidden">
        <History />
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <OfflineBanner />
        <div className="min-h-0 flex-1">{active.messages.length ? <Conversation /> : <Welcome />}</div>
      </div>
    </div>
  );
}

export function App() {
  const [store] = useState(() => createChatStore(site.program.value));
  return (
    <ChatProvider store={store}>
      <Shell />
    </ChatProvider>
  );
}
