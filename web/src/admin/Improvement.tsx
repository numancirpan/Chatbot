import { getCandidates, getGroups } from "@/admin/api";
import { CandidateList } from "@/admin/CandidateList";
import { GroupList } from "@/admin/GroupList";
import { Failed, Loading } from "@/admin/LoadState";
import { useLoad } from "@/admin/use-load";
import { useI18n } from "@/i18n";

/** Gelişim sekmesi: cevapsız sorulardan işe, işten ölçülebilir test adayına giden yol. */
export function Improvement({ onExpired }: { onExpired: () => void }) {
  const { t } = useI18n();
  const groups = useLoad(getGroups, onExpired);
  const candidates = useLoad(getCandidates, onExpired);
  return (
    <div className="space-y-10">
      <section>
        <h2 className="text-xl font-bold">{t("group.title")}</h2>
        <p className="mt-1 text-sm text-muted-foreground">{t("group.note")}</p>
        {groups.failed ? (
          <Failed onRetry={groups.refresh} />
        ) : groups.data ? (
          <GroupList data={groups.data} onChanged={groups.refresh} onCandidate={candidates.refresh} onExpired={onExpired} />
        ) : (
          <Loading />
        )}
      </section>
      <section>
        <h2 className="text-xl font-bold">{t("candidate.title")}</h2>
        <p className="mt-1 text-sm text-muted-foreground">{t("candidate.note")}</p>
        {candidates.failed ? (
          <Failed onRetry={candidates.refresh} />
        ) : candidates.data ? (
          <CandidateList items={candidates.data.items} onChanged={candidates.refresh} onExpired={onExpired} />
        ) : (
          <Loading />
        )}
      </section>
    </div>
  );
}
