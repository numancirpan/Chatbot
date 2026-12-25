import { DownloadIcon } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/i18n";
import { ApiError } from "@/lib/api";

/**
 * Ekrandaki süzgece uyan bütün kayıtları indirir. Düz bağlantı olamaz: jeton adreste değil istek
 * başlığında gider, bu yüzden dosya önce alınır, sonra tarayıcıya verilir.
 */
export function CsvButton({ name, load, onExpired }: { name: string; load: () => Promise<Blob>; onExpired: () => void }) {
  const { t } = useI18n();
  const [state, setState] = useState<"idle" | "busy" | "failed">("idle");
  const download = async () => {
    setState("busy");
    try {
      const url = URL.createObjectURL(await load());
      const link = document.createElement("a");
      link.href = url;
      link.download = `${name}-${new Date().toISOString().slice(0, 10)}.csv`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 10_000); // indirme başlamadan silinmesin
      setState("idle");
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) onExpired();
      else setState("failed");
    }
  };
  return (
    <div className="mt-3">
      <Button variant="outline" disabled={state === "busy"} onClick={() => void download()}>
        <DownloadIcon />
        {t("admin.csv")}
      </Button>
      {state === "failed" ? (
        <p role="alert" className="mt-2 text-destructive">
          {t("admin.csvFailed")}
        </p>
      ) : null}
    </div>
  );
}
