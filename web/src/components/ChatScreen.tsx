import { useEffect, useState } from "react";
import { useChat } from "@/chat/ChatProvider";
import { WINDOW_COUNT } from "@/components/Building";
import { CampusScene } from "@/components/CampusScene";
import { Composer, ComposerNote, focusComposer } from "@/components/Composer";
import type { Conversation } from "@/components/Conversation";
import { LEAVE_MS, Stage } from "@/components/Stage";
import { Button } from "@/components/ui/button";
import { WelcomeQuestions, WelcomeTitle } from "@/components/Welcome";
import { useI18n } from "@/i18n";
import { canAnimate } from "@/lib/motion";
import { useProgram } from "@/lib/program";
import { cn } from "@/lib/utils";

// Mesaj listesi (assistant-ui ve Markdown) ilk açılışta gerekmez: karşılama ekranı çizildikten sonra
// arka planda iner. React.lazy yerine elle, çünkü lazy hazır kodda bile bir an boş çizer ve bina
// konacağı simgeyi bulamazdı.
let loaded: typeof Conversation | null = null;

function useConversation(needed: boolean) {
  const [state, setState] = useState({ View: loaded, failed: false });
  useEffect(() => {
    if (loaded) return;
    const load = () =>
      void import("@/components/Conversation").then(
        (module) => {
          loaded = module.Conversation;
          setState({ View: loaded, failed: false });
        },
        () => setState({ View: null, failed: true }),
      );
    if (needed) return load();
    const timer = setTimeout(load, 300);
    return () => clearTimeout(timer);
  }, [needed]);
  return state;
}

/** Soru ekranı ve sohbet. İkisi tek ekrandır: yazı alanı ve manzara aynı kalır, Stage yerlerini değiştirir. */
export function ChatScreen() {
  const { t, language } = useI18n();
  const { store, active } = useChat();
  const { program } = useProgram();
  const [draft, setDraft] = useState("");
  const { View, failed } = useConversation(active.messages.length > 0);

  // Mesaj eklendikten sonra karşılama ekranı kısa bir süre daha durur ve söner, sonra sohbet düzeni gelir.
  const empty = !active.messages.length;
  const [entered, setEntered] = useState(false);
  useEffect(() => {
    if (empty) return setEntered(false);
    const timer = setTimeout(() => setEntered(true), LEAVE_MS);
    return () => clearTimeout(timer);
  }, [empty]);
  const leaving = !empty && !entered && canAnimate();
  const home = empty || leaving;

  const last = active.messages.at(-1);
  const running = last?.role === "assistant" && last.status === "running";
  const ask = (text: string) => {
    if (running || text.trim().length < 2) return;
    setDraft("");
    void store.send(text, language, program);
    focusComposer();
  };

  // overflow-hidden değil overflow-clip: hidden kesilen yeri yine de kaydırır; ekran dışındaki bir öğe
  // odaklanınca tarayıcı bütün sayfayı yukarı iter ve ekran boş kalırdı. clip hiç kaydırmaz.
  return (
    <Stage
      screen={home ? "home" : "chat"}
      leaving={leaving}
      chatId={active.id}
      className={cn("relative min-h-0 flex-1", home ? "overflow-y-auto" : "overflow-clip")}
    >
      <div className={cn("relative flex flex-col items-center overflow-clip", home ? "on-hero min-h-full" : "h-full")}>
        <CampusScene hidden={!home} lit={leaving ? WINDOW_COUNT : Math.min(WINDOW_COUNT, Math.ceil(draft.trim().length / 4))} />
        {home ? <WelcomeTitle /> : null}
        {!home && View ? <View /> : null}
        {!home && !View ? (
          <div className="min-h-0 w-full flex-1 px-4.5 py-6 text-center">
            {failed ? (
              <div role="alert">
                <p className="mb-3">{t("chat.loadFailed")}</p>
                <Button onClick={() => window.location.reload()}>{t("chat.reload")}</Button>
              </div>
            ) : null}
          </div>
        ) : null}
        <div data-composer className="rise relative z-10 w-full max-w-180 shrink-0 px-3.5 [--n:2]">
          <Composer
            value={draft}
            onChange={setDraft}
            onSend={() => ask(draft)}
            onStop={store.stop}
            running={running}
            first={home}
            className={home ? "border-transparent shadow-lg dark:border-border" : undefined}
          />
        </div>
        {home ? (
          <WelcomeQuestions onAsk={ask} />
        ) : (
          <div className="w-full max-w-180 shrink-0 px-4 pt-2 pb-[max(0.75rem,env(safe-area-inset-bottom))] text-muted-foreground">
            <ComposerNote />
          </div>
        )}
      </div>
    </Stage>
  );
}
