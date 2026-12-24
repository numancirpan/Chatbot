import { ArrowLeftIcon, LoaderCircleIcon, LogOutIcon, ThumbsDownIcon, ThumbsUpIcon } from "lucide-react";
import { useCallback, useEffect, useId, useState, type FormEvent, type ReactNode } from "react";
import { getFeedback, getStats, hasToken, login, logout, type FeedbackItem, type FeedbackPage, type Rating, type Stats } from "@/admin/api";
import { Button, buttonVariants } from "@/components/ui/button";
import { site } from "@/config/site";
import { useI18n } from "@/i18n";
import type { StringKey } from "@/i18n/strings";
import { displayText } from "@/lib/answer";
import { ApiError } from "@/lib/api";
import { cn } from "@/lib/utils";

function loginError(error: unknown): StringKey {
  if (!(error instanceof ApiError)) return "admin.failed";
  if (error.kind === "network") return "error.network";
  if (error.status === 401) return "admin.wrong";
  if (error.status === 404) return "admin.disabled";
  if (error.status === 429) return "admin.locked";
  return "admin.failed";
}

function Login({ expired, onLogin }: { expired: boolean; onLogin: () => void }) {
  const { t } = useI18n();
  const id = useId();
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<StringKey | null>(expired ? "admin.expired" : null);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await login(password);
      onLogin();
    } catch (cause) {
      setError(loginError(cause));
      setBusy(false);
    }
  };

  return (
    <form onSubmit={(event) => void submit(event)} className="mx-auto mt-10 max-w-sm space-y-3">
      <label htmlFor={id} className="block font-semibold">
        {t("admin.password")}
      </label>
      <input
        id={id}
        type="password"
        autoComplete="current-password"
        autoFocus
        required
        value={password}
        onChange={(event) => setPassword(event.target.value)}
        aria-invalid={error === "admin.wrong"}
        aria-describedby={error ? `${id}-hata` : undefined}
        className="h-12 w-full rounded-xl border border-muted-foreground/60 bg-card px-4"
      />
      {error ? (
        <p id={`${id}-hata`} role="alert" className="text-destructive">
          {t(error)}
        </p>
      ) : null}
      <Button type="submit" size="lg" className="w-full" disabled={busy || !password}>
        {t("admin.login")}
      </Button>
    </form>
  );
}

/** wide: iki sütun kaplar; "mobile" yalnızca dar ekranda, satırda boş hücre kalmasın diye. */
function Figure({ label, children, wide }: { label: string; children: ReactNode; wide?: "always" | "mobile" }) {
  return (
    <div className={cn("bg-card px-4 py-3", wide && "col-span-2", wide === "mobile" && "md:col-span-1")}>
      <dt className="text-sm text-muted-foreground">{label}</dt>
      <dd className="font-semibold break-words">{children}</dd>
    </div>
  );
}

function Overview({ stats }: { stats: Stats }) {
  const { t, language } = useI18n();
  const number = (value: number) => value.toLocaleString(language);
  const month = stats.feedback.daily.reduce((sum, day) => ({ up: sum.up + day.up, down: sum.down + day.down }), { up: 0, down: 0 });
  const crawled = new Date(stats.data.last_crawled);
  const grid = "grid grid-cols-2 gap-px overflow-hidden rounded-xl border bg-border";
  return (
    <div className="space-y-4">
      <dl className={cn(grid, "md:grid-cols-5")}>
        <Figure label={t("admin.total")} wide="mobile">
          {number(stats.feedback.total)}
        </Figure>
        <Figure label={t("admin.up")}>{number(stats.feedback.up)}</Figure>
        <Figure label={t("admin.down")}>{number(stats.feedback.down)}</Figure>
        <Figure label={t("admin.month")} wide="always">
          {t("admin.monthValue", month)}
        </Figure>
      </dl>
      <section aria-label={t("admin.data")}>
        <dl className={cn(grid, "md:grid-cols-5")}>
          <Figure label={t("admin.documents")}>{number(stats.data.documents)}</Figure>
          <Figure label={t("admin.chunks")}>{number(stats.data.chunks)}</Figure>
          <Figure label={t("admin.crawled")} wide="mobile">
            {Number.isNaN(crawled.getTime()) ? "–" : crawled.toLocaleDateString(language, { dateStyle: "medium" })}
          </Figure>
          <Figure label={t("admin.model")} wide="always">
            {stats.model || "–"}
          </Figure>
        </dl>
      </section>
    </div>
  );
}

function Item({ item }: { item: FeedbackItem }) {
  const { t, language } = useI18n();
  const Icon = item.rating === "up" ? ThumbsUpIcon : ThumbsDownIcon;
  return (
    <li className="space-y-2 py-4">
      <p className="flex flex-wrap items-center gap-x-3 text-sm text-muted-foreground">
        <span className={cn("inline-flex items-center gap-1.5 font-semibold", item.rating === "up" ? "text-link" : "text-destructive")}>
          <Icon className="size-4" aria-hidden />
          {t(item.rating === "up" ? "admin.up" : "admin.down")}
        </span>
        <time dateTime={item.created_at}>
          {new Date(item.created_at).toLocaleString(language, { dateStyle: "medium", timeStyle: "short" })}
        </time>
        <span className="uppercase">{item.language}</span>
        <span>{item.model}</span>
      </p>
      <p className="font-semibold break-words">{item.query}</p>
      {item.note ? (
        <p className="break-words whitespace-pre-wrap">
          <span className="text-muted-foreground">{t("admin.note")}: </span>
          {item.note}
        </p>
      ) : null}
      <details>
        <summary className="flex min-h-11 cursor-pointer items-center text-link underline underline-offset-4">
          {t("admin.showAnswer")}
        </summary>
        <p className="break-words whitespace-pre-wrap">{displayText(item.answer)}</p>
        <ul className="mt-2 text-sm">
          {item.sources
            .filter((url) => /^https?:\/\//.test(url))
            .map((url) => (
              <li key={url}>
                <a href={url} target="_blank" rel="noreferrer" className="break-all text-link underline">
                  {url}
                </a>
              </li>
            ))}
        </ul>
      </details>
    </li>
  );
}

const FILTERS: [Rating, StringKey][] = [
  [null, "admin.all"],
  ["down", "admin.down"],
  ["up", "admin.up"],
];

function Panel({ onExpired }: { onExpired: () => void }) {
  const { t } = useI18n();
  const [rating, setRating] = useState<Rating>(null);
  const [stats, setStats] = useState<Stats | null>(null);
  const [page, setPage] = useState<FeedbackPage | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);

  const fail = useCallback(
    (error: unknown) => {
      if (error instanceof ApiError && error.status === 401) onExpired();
      else setFailed(true);
    },
    [onExpired],
  );

  useEffect(() => {
    let current = true;
    getStats().then(
      (value) => current && setStats(value),
      (error: unknown) => current && fail(error),
    );
    return () => void (current = false);
  }, [attempt, fail]);

  useEffect(() => {
    let current = true; // süzgeç değişirse geç gelen eski liste yazılmaz
    setPage(null);
    getFeedback(rating).then(
      (value) => current && setPage(value),
      (error: unknown) => current && fail(error),
    );
    return () => void (current = false);
  }, [rating, attempt, fail]);

  const [loadingMore, setLoadingMore] = useState(false);
  const more = async () => {
    if (!page?.next_before_id) return;
    setLoadingMore(true);
    try {
      const next = await getFeedback(rating, page.next_before_id);
      // Beklerken süzgeç değiştiyse liste artık başka; bu sayfa ona eklenmez.
      setPage((now) => (now === page ? { ...next, items: [...page.items, ...next.items] } : now));
    } catch (error) {
      fail(error);
    } finally {
      setLoadingMore(false);
    }
  };

  if (failed) {
    return (
      <div role="alert" className="space-y-3">
        <p>{t("admin.failed")}</p>
        <Button
          variant="outline"
          onClick={() => {
            setFailed(false);
            setAttempt((value) => value + 1);
          }}
        >
          {t("error.retry")}
        </Button>
      </div>
    );
  }
  const loading = (
    <p role="status" className="flex items-center gap-2 py-4 text-muted-foreground">
      <LoaderCircleIcon className="size-5 animate-spin" aria-hidden />
      {t("admin.loading")}
    </p>
  );
  return (
    <div className="space-y-8">
      {stats ? <Overview stats={stats} /> : loading}
      <section>
        <h2 className="text-xl font-bold">{t("admin.feedback")}</h2>
        <div role="group" aria-label={t("admin.filter")} className="mt-3 flex flex-wrap gap-2">
          {FILTERS.map(([value, label]) => (
            <Button
              key={label}
              variant={rating === value ? "default" : "outline"}
              aria-pressed={rating === value}
              onClick={() => setRating(value)}
            >
              {t(label)}
            </Button>
          ))}
        </div>
        {!page ? loading : page.items.length === 0 ? <p className="py-4 text-muted-foreground">{t("admin.empty")}</p> : null}
        {page?.items.length ? (
          <ul className="mt-2 divide-y">
            {page.items.map((item) => (
              <Item key={item.id} item={item} />
            ))}
          </ul>
        ) : null}
        {page?.next_before_id ? (
          <Button variant="outline" disabled={loadingMore} onClick={() => void more()}>
            {t("admin.more")}
          </Button>
        ) : null}
      </section>
    </div>
  );
}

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
      <main className="mx-auto max-w-4xl px-4 py-6">
        {signedIn ? <Panel onExpired={onExpired} /> : <Login expired={expired} onLogin={() => setSignedIn(true)} />}
      </main>
    </div>
  );
}
