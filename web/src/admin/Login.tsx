import { useId, useState, type FormEvent } from "react";
import { login } from "@/admin/api";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/i18n";
import type { StringKey } from "@/i18n/strings";
import { ApiError } from "@/lib/api";

function loginError(error: unknown): StringKey {
  if (!(error instanceof ApiError)) return "admin.failed";
  if (error.kind === "network") return "error.network";
  if (error.status === 401) return "admin.wrong";
  if (error.status === 404) return "admin.disabled";
  if (error.status === 429) return "admin.locked";
  return "admin.failed";
}

export function Login({ expired, onLogin }: { expired: boolean; onLogin: () => void }) {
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
