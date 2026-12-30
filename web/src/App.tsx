import { useState } from "react";
import { flushSync } from "react-dom";
import { ChatProvider, useChat } from "@/chat/ChatProvider";
import { createChatStore } from "@/chat/store";
import { Announcements } from "@/components/Announcements";
import { ChatScreen } from "@/components/ChatScreen";
import { focusComposer } from "@/components/Composer";
import { Header } from "@/components/Header";
import { History } from "@/components/History";
import { OfflineBanner } from "@/components/OfflineBanner";
import { panelId, tabId, Tabs, type View } from "@/components/Tabs";
import { Sheet, SheetContent, SheetTitle } from "@/components/ui/sheet";
import { useI18n } from "@/i18n";
import { ProgramProvider } from "@/lib/program";
import { readItem, writeItem } from "@/lib/storage";
import { useMediaQuery } from "@/lib/use-media-query";
import { cn } from "@/lib/utils";

function Shell() {
  const { t } = useI18n();
  const { store } = useChat();
  const wide = useMediaQuery("(min-width: 768px)");
  // Masaüstündeki seçim hatırlanır; telefondaki panel her zaman kapalı başlar.
  const [panel, setPanel] = useState(() => readItem("panel") !== "gizli");
  const [sheet, setSheet] = useState(false);
  const [view, setView] = useState<View>("chat");

  // Sohbet açan her düğme önce soru sekmesine döner; gizli sekmedeki yazı alanına odak verilemez.
  const showChat = () => flushSync(() => setView("chat"));

  const toggleMenu = () => {
    if (!wide) return setSheet(true);
    writeItem("panel", panel ? "gizli" : "acik");
    setPanel(!panel);
  };

  return (
    <div className="flex h-dvh overflow-clip">
      <a
        href="#soru"
        onClick={showChat}
        className="sr-only z-50 rounded-xl bg-primary px-4 py-3 font-semibold text-primary-foreground focus:not-sr-only focus:fixed focus:top-2 focus:left-2"
      >
        {t("nav.skip")}
      </a>
      <aside
        inert={!panel}
        className={cn(
          "flex w-72 shrink-0 border-r bg-sidebar transition-[margin-left,visibility] duration-300 ease-out max-md:hidden",
          !panel && "invisible -ml-72",
        )}
      >
        <History
          onNavigate={() => {
            showChat();
            focusComposer();
          }}
        />
      </aside>
      <Sheet open={sheet && !wide} onOpenChange={setSheet}>
        <SheetContent closeLabel={t("nav.close")}>
          <SheetTitle className="sr-only">{t("nav.title")}</SheetTitle>
          <History
            onNavigate={() => {
              setView("chat");
              setSheet(false);
            }}
          />
        </SheetContent>
      </Sheet>
      <div className="flex min-w-0 flex-1 flex-col">
        <OfflineBanner />
        <Header
          menuOpen={wide ? panel : sheet}
          onMenu={toggleMenu}
          onNewChat={() => {
            store.newChat();
            showChat();
            focusComposer();
          }}
        />
        <Tabs view={view} onChange={setView} />
        {/* Sohbet gizlenir ama kaldırılmaz: yazılmakta olan yanıt ve yarım kalan soru durur. */}
        <div role="tabpanel" id={panelId("chat")} aria-labelledby={tabId("chat")} hidden={view !== "chat"} className="flex min-h-0 flex-1 flex-col">
          <ChatScreen />
        </div>
        <div
          role="tabpanel"
          id={panelId("announcements")}
          aria-labelledby={tabId("announcements")}
          hidden={view !== "announcements"}
          tabIndex={0}
          // relative: içindeki sr-only yazılar (absolute) sayfanın kendisini uzatıp ikinci kaydırma çubuğu çıkarmasın
          className="relative min-h-0 flex-1 overflow-y-auto"
        >
          {view === "announcements" ? <Announcements /> : null}
        </div>
      </div>
    </div>
  );
}

export function App() {
  const [store] = useState(createChatStore);
  return (
    <ProgramProvider>
      <ChatProvider store={store}>
        <Shell />
      </ChatProvider>
    </ProgramProvider>
  );
}
