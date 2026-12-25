import { ArrowLeftIcon, LogOutIcon } from "lucide-react";
import { useCallback, useState } from "react";
import { hasToken, logout } from "@/admin/api";
import { Login } from "@/admin/Login";
import { Panel } from "@/admin/Panel";
import { Button, buttonVariants } from "@/components/ui/button";
import { site } from "@/config/site";
import { useI18n } from "@/i18n";

/** Yönetim sayfasının çerçevesi: üst çubuk ve oturuma göre giriş formu ya da panel. */
export default function AdminPage() {
  const { t, pick } = useI18n();
  const [signedIn, setSignedIn] = useState(hasToken);
  const [expired, setExpired] = useState(false);
  const onExpired = useCallback(() => {
    setExpired(true);
    setSignedIn(false);
  }, []);

  return (
    <div className="h-dvh overflow-y-auto">
      <header className="border-b">
        <div className="mx-auto flex max-w-4xl items-center gap-2 px-4 py-2">
          <a href="#/" className={buttonVariants({ variant: "ghost", size: "icon" })} aria-label={t("admin.back")} title={t("admin.back")}>
            <ArrowLeftIcon />
          </a>
          <div className="min-w-0 flex-1 leading-tight">
            <h1 className="font-bold">{t("admin.title")}</h1>
            <p className="truncate text-sm text-muted-foreground">{pick(site.university)}</p>
          </div>
          {signedIn ? (
            <Button
              variant="ghost"
              onClick={() => {
                setExpired(false);
                setSignedIn(false);
                void logout();
              }}
            >
              <LogOutIcon />
              {t("admin.logout")}
            </Button>
          ) : null}
        </div>
      </header>
      <main className="mx-auto max-w-4xl px-4 pt-2 pb-6">
        {signedIn ? <Panel onExpired={onExpired} /> : <Login expired={expired} onLogin={() => setSignedIn(true)} />}
      </main>
    </div>
  );
}
