import { useCallback, useState } from "react";
import { getQuestions, getQuestionsCsv, trackQuestion } from "@/admin/api";
import { csvName, DownloadButton } from "@/admin/DownloadButton";
import { PagedList } from "@/admin/PagedList";
import { toQuery, UNANSWERED_VIEW } from "@/admin/question-filters";
import { QuestionFilterForm } from "@/admin/QuestionFilterForm";
import { QuestionItem } from "@/admin/QuestionItem";
import { ReviewControls } from "@/admin/ReviewControls";
import { usePages } from "@/admin/use-pages";
import { useI18n } from "@/i18n";

/** Sorular sekmesi. Panelin amacı eksikleri göstermek olduğu için "Cevapsızlar" görünümüyle açılır. */
export function QuestionList({ onExpired }: { onExpired: () => void }) {
  const { t } = useI18n();
  const [filters, setFilters] = useState(UNANSWERED_VIEW);
  const load = useCallback((beforeId: number | null) => getQuestions(toQuery(filters), beforeId), [filters]);
  const pages = usePages(load, onExpired);
  const change = useCallback((patch: Partial<typeof filters>) => setFilters((now) => ({ ...now, ...patch })), []);
  return (
    <>
      <QuestionFilterForm value={filters} onChange={change} />
      <DownloadButton label="admin.csv" filename={csvName("sorular")} load={() => getQuestionsCsv(toQuery(filters))} onExpired={onExpired} />
      <p className="mt-3 text-sm text-muted-foreground">{t("admin.questionsNote")}</p>
      <PagedList pages={pages} empty="admin.questionsEmpty">
        {(item) => (
          <>
            <QuestionItem item={item} />
            <ReviewControls item={item} onSave={(patch) => pages.update(trackQuestion(item.id, patch))} />
          </>
        )}
      </PagedList>
    </>
  );
}
