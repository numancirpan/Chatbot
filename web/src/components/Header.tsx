import { MenuIcon, MoonIcon, PlusIcon, SunIcon } from "lucide-react";
import { useChat } from "@/chat/ChatProvider";
import { ProgramSelect } from "@/components/ProgramSelect";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/i18n";
import { useTheme } from "@/lib/theme";
import { cn } from "@/lib/utils";

const onHero = "text-hero-foreground hover:bg-white/15 hover:text-hero-foreground";

interface Props {
  /** Geçmiş paneli açık mı; masaüstünde yan panel, telefonda üstte açılan panel. */
  menuOpen: boolean;
  onMenu: () => void;
  onNewChat: () => void;
}

/** Üst çubuk: geçmiş, bölüm, dil, tema ve sohbetteyken yeni sohbet. */
export function Header({ menuOpen, onMenu, onNewChat }: Props) {
  const { t, language, setLanguage } = useI18n();
  const { theme, toggle } = useTheme();
  const { active } = useChat();

  return (
    <header className="on-hero relative z-20 flex shrink-0 items-center gap-0.5 bg-hero px-2 py-1.5 text-hero-foreground md:px-3 md:py-2">
      <Button variant="ghost" size="icon" className={onHero} onClick={onMenu} aria-label={t("nav.menu")} title={t("nav.menu")} aria-expanded={menuOpen}>
        <MenuIcon />
      </Button>
      <div className="min-w-0 flex-1">
        <ProgramSelect panelOpen={menuOpen} />
      </div>
      <Button
        variant="ghost"
        size="icon"
        className={cn(onHero, "text-[0.9375rem] uppercase")}
        onClick={() => setLanguage(language === "tr" ? "en" : "tr")}
        aria-label={t("language.switch")}
        title={t("language.switch")}
      >
        {language === "tr" ? "en" : "tr"}
      </Button>
      <Button variant="ghost" size="icon" className={onHero} onClick={toggle} aria-label={t(theme === "dark" ? "theme.toLight" : "theme.toDark")}>
        {theme === "dark" ? <SunIcon /> : <MoonIcon />}
      </Button>
      {active.messages.length ? (
        <Button variant="ghost" size="icon" className={onHero} onClick={onNewChat} aria-label={t("chat.new")} title={t("chat.new")}>
          <PlusIcon />
        </Button>
      ) : null}
    </header>
  );
}
