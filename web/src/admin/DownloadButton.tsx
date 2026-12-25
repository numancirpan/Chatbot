import { DownloadIcon } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/i18n";
import type { StringKey } from "@/i18n/strings";
import { ApiError } from "@/lib/api";

/** Bugünün tarihiyle dosya adı: art arda indirilen dosyalar karışmasın. */
export const csvName = (name: string) => `${name}-${new Date().toISOString().slice(0, 10)}.csv`;

/**
 * Sunucunun ürettiği dosyayı (CSV, JSON) indirir. Düz bağlantı olamaz: jeton adreste değil istek
 * başlığında gider, bu yüzden dosya önce alınır, sonra tarayıcıya verilir.
 */
export function DownloadButton({
  label,
  filename,
  load,
  onExpired,
}: {
  label: StringKey;
  filename: string;
  load: () => Promise<Blob>;
  onExpired: () => void;
}) {
  const { t } = useI18n();
  const [state, setState] = useState<"idle" | "busy" | "failed">("idle");
  const download = async () => {
    setState("busy");
    try {
      const url = URL.createObjectURL(await load());
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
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
        {t(label)}
      </Button>
      {state === "failed" ? (
        <p role="alert" className="mt-2 text-destructive">
          {t("admin.csvFailed")}
        </p>
      ) : null}
    </div>
  );
}
