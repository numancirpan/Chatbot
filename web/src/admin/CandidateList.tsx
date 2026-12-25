import { useState } from "react";
import { deleteCandidate, getCandidatesJson, type Candidate } from "@/admin/api";
import { DownloadButton } from "@/admin/DownloadButton";
import { REASON_LABELS } from "@/admin/reasons";
import { SourceLinks } from "@/admin/SourceLinks";
import { ConfirmDialog } from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/i18n";
import { ApiError } from "@/lib/api";

/** Test adayları. 90 günde silinmedikleri için elle silinebilirler; ölçüme girmeleri JSON indirilerek olur. */
export function CandidateList({ items, onChanged, onExpired }: { items: Candidate[]; onChanged: () => void; onExpired: () => void }) {
  const { t } = useI18n();
  const [failed, setFailed] = useState(false);
  const remove = async (id: number) => {
    setFailed(false);
    try {
      await deleteCandidate(id);
      onChanged();
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) onExpired();
      else setFailed(true);
    }
  };
  if (!items.length) return <p className="py-4 text-muted-foreground">{t("candidate.empty")}</p>;
  return (
    <>
      <DownloadButton label="candidate.download" filename="test_candidates.json" load={getCandidatesJson} onExpired={onExpired} />
      {failed ? (
        <p role="alert" className="mt-2 text-destructive">
          {t("review.failed")}
        </p>
      ) : null}
      <ul className="mt-2 divide-y">
        {items.map((item) => (
          <li key={item.id} className="space-y-2 py-4">
            <p className="font-semibold break-words whitespace-pre-wrap">{item.query}</p>
            <p className="break-words whitespace-pre-wrap">{item.expected_answer}</p>
            {item.source_url ? <SourceLinks urls={[item.source_url]} /> : null}
            <div className="flex flex-wrap items-center gap-x-4">
              {item.reason ? <span className="text-sm text-muted-foreground">{t(REASON_LABELS[item.reason])}</span> : null}
              <ConfirmDialog
                trigger={
                  <Button variant="ghost" className="-ml-4">
                    {t("delete.confirm")}
                  </Button>
                }
                title={t("candidate.deleteTitle")}
                body={t("candidate.deleteBody", { query: item.query })}
                cancel={t("delete.cancel")}
                confirm={t("delete.confirm")}
                onConfirm={() => void remove(item.id)}
              />
            </div>
          </li>
        ))}
      </ul>
    </>
  );
}
