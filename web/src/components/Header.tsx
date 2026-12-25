import { MenuIcon, MoonIcon, SunIcon } from "lucide-react";
import { useState } from "react";
import { History } from "@/components/History";
import { Logo } from "@/components/Logo";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import { site } from "@/config/site";
import { useI18n } from "@/i18n";
import { useTheme } from "@/lib/theme";
import { cn } from "@/lib/utils";

/** onHero: karşılama ekranında üst çubuk renkli alanın parçasıdır. */
export function Header({ onHero }: { onHero: boolean }) {
  const { t, pick, language, setLanguage } = useI18n();
  const { theme, toggle } = useTheme();
  const [open, setOpen] = useState(false);
  const iconButton = onHero ? "text-hero-foreground hover:bg-white/15 hover:text-hero-foreground" : "text-foreground";

  return (
    <header
      className={cn(
        "flex shrink-0 items-center gap-1 px-2 py-1.5 md:px-6 md:py-2.5",
        onHero ? "on-hero text-hero-foreground" : "max-md:border-b",
      )}
    >
      <Sheet open={open} onOpenChange={setOpen}>
        <SheetTrigger asChild>
          <Button variant="ghost" size="icon" className={cn("md:hidden", iconButton)} aria-label={t("nav.open")}>
            <MenuIcon />
          </Button>
        </SheetTrigger>
        <SheetContent closeLabel={t("nav.close")}>
          <SheetTitle className="sr-only">{t("nav.title")}</SheetTitle>
          <History onNavigate={() => setOpen(false)} />
        </SheetContent>
      </Sheet>

      <Logo className="md:hidden" />
      <div className="ml-1 min-w-0 flex-1 leading-tight">
        <p className="truncate font-heading text-base font-bold md:hidden">{pick(site.university)}</p>
        <p
          className={cn(
            "truncate text-[0.8125rem] md:text-base md:font-semibold",
            onHero ? "text-hero-muted md:text-hero-foreground" : "text-muted-foreground md:text-foreground",
          )}
        >
          {pick(site.program.label)}
        </p>
      </div>

      <button
        type="button"
        onClick={() => setLanguage(language === "tr" ? "en" : "tr")}
        aria-label={t("language.switch")}
        className="flex h-11 shrink-0 items-center gap-1.5 rounded-xl px-1.5 text-sm"
      >
        {(["tr", "en"] as const).map((code) => (
          <span
            key={code}
            className={cn("border-b-2 py-0.5 uppercase", code === language ? "border-hero-accent font-semibold" : "border-transparent")}
          >
            {code}{" "}
          </span>
        ))}
      </button>
      <Button
        variant="ghost"
        size="icon"
        className={iconButton}
        onClick={toggle}
        aria-label={t(theme === "dark" ? "theme.toLight" : "theme.toDark")}
      >
        {theme === "dark" ? <SunIcon /> : <MoonIcon />}
      </Button>
    </header>
  );
}
