import { useCallback, useState } from "react";
import { getQuestions, getQuestionsCsv, trackQuestion } from "@/admin/api";
import { csvName, DownloadButton } from "@/admin/DownloadButton";
import { PagedList } from "@/admin/PagedList";
import { toQuery, type QuestionFilters } from "@/admin/question-filters";
import { QuestionFilterForm } from "@/admin/QuestionFilterForm";
import { QuestionItem } from "@/admin/QuestionItem";
import { ReviewControls } from "@/admin/ReviewControls";
import { usePages } from "@/admin/use-pages";
import { useI18n } from "@/i18n";

/** Sorular sekmesi: sorulan her soru ve yanıtı. initial, sekme açılırken seçili gelen süzgeçtir. */
export function QuestionList({ initial, onExpired }: { initial: QuestionFilters; onExpired: () => void }) {
  const { t } = useI18n();
  const [filters, setFilters] = useState(initial);
  const load = useCallback((beforeId: number | null) => getQuestions(toQuery(filters), beforeId), [filters]);
  const pages = usePages(load, onExpired);
  const change = useCallback((patch: Partial<QuestionFilters>) => setFilters((now) => ({ ...now, ...patch })), []);
  return (
    <>
      <QuestionFilterForm value={filters} onChange={change} />
      <DownloadButton label="admin.csv" filename={csvName("sorular")} load={() => getQuestionsCsv(toQuery(filters))} onExpired={onExpired} />
      <p className="mt-3 text-sm text-muted-foreground">{t("admin.questionsNote")}</p>
      <PagedList pages={pages} empty="admin.questionsEmpty">
        {(item) => (
          <>
            <QuestionItem item={item} onExpired={onExpired} />
            <ReviewControls item={item} onSave={(patch) => pages.update(trackQuestion(item.id, patch))} />
          </>
        )}
      </PagedList>
    </>
  );
}
