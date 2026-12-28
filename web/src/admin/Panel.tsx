import { useEffect, useState } from "react";
import { getStats, type Stats } from "@/admin/api";
import { FeedbackList } from "@/admin/FeedbackList";
import { Improvement } from "@/admin/Improvement";
import { Failed, Loading } from "@/admin/LoadState";
import { Overview } from "@/admin/Overview";
import { ALL_VIEW, UNANSWERED_VIEW } from "@/admin/question-filters";
import { QuestionList } from "@/admin/QuestionList";
import { SystemInfo } from "@/admin/SystemInfo";
import { useLoadErrors } from "@/admin/use-load-errors";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useI18n } from "@/i18n";

/** Giriş yapılmış panel: sekmeler. Özet ve Sistem aynı /admin/stats cevabını paylaşır, bir kez istenir. */
export function Panel({ onExpired }: { onExpired: () => void }) {
  const { t } = useI18n();
  const { failed, attempt, fail, retry } = useLoadErrors(onExpired);
  const [stats, setStats] = useState<Stats | null>(null);
  const [tab, setTab] = useState("summary");
  // Sekmeden girilince bütün sorular, özetteki "Cevapsızları göster" ile girilince yalnız onlar görünür.
  const [questionView, setQuestionView] = useState(ALL_VIEW);
  const openQuestions = (view: typeof ALL_VIEW) => {
    setQuestionView(view);
    setTab("questions");
  };

  useEffect(() => {
    let current = true;
    getStats().then(
      (value) => current && setStats(value),
      (error: unknown) => current && fail(error),
    );
    return () => void (current = false);
  }, [attempt, fail]);

  const waiting = failed ? <Failed onRetry={retry} /> : <Loading />;
  return (
    <Tabs value={tab} onValueChange={(next) => (next === "questions" ? openQuestions(ALL_VIEW) : setTab(next))}>
      <TabsList aria-label={t("admin.sections")}>
        <TabsTrigger value="summary">{t("admin.summary")}</TabsTrigger>
        <TabsTrigger value="questions">{t("admin.questions")}</TabsTrigger>
        <TabsTrigger value="feedback">{t("admin.feedback")}</TabsTrigger>
        <TabsTrigger value="improvement">{t("admin.improvement")}</TabsTrigger>
        <TabsTrigger value="system">{t("admin.system")}</TabsTrigger>
      </TabsList>
      <TabsContent value="summary">
        {stats ? <Overview stats={stats} onShowUnanswered={() => openQuestions(UNANSWERED_VIEW)} /> : waiting}
      </TabsContent>
      <TabsContent value="questions">
        <QuestionList initial={questionView} onExpired={onExpired} />
      </TabsContent>
      <TabsContent value="feedback">
        <FeedbackList onExpired={onExpired} />
      </TabsContent>
      <TabsContent value="improvement">
        <Improvement onExpired={onExpired} />
      </TabsContent>
      <TabsContent value="system">{stats ? <SystemInfo stats={stats} /> : waiting}</TabsContent>
    </Tabs>
  );
}
