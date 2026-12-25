import { LoaderCircleIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/i18n";

export function Loading() {
  const { t } = useI18n();
  return (
    <p role="status" className="flex items-center gap-2 py-4 text-muted-foreground">
      <LoaderCircleIcon className="size-5 animate-spin" aria-hidden />
      {t("admin.loading")}
    </p>
  );
}

export function Failed({ onRetry }: { onRetry: () => void }) {
  const { t } = useI18n();
  return (
    <div role="alert" className="space-y-3 py-4">
      <p>{t("admin.failed")}</p>
      <Button variant="outline" onClick={onRetry}>
        {t("error.retry")}
      </Button>
    </div>
  );
}
