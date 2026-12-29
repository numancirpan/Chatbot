import { useState } from "react";
import { trackGroup, type Group, type GroupPage, type Reason, type Review } from "@/admin/api";
import { CandidateForm } from "@/admin/CandidateForm";
import { FeedbackItem } from "@/admin/FeedbackItem";
import { QuestionItem } from "@/admin/QuestionItem";
import { REASON_LABELS, REASONS } from "@/admin/reasons";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";
import { useI18n } from "@/i18n";
import { ApiError } from "@/lib/api";

interface Props {
  onChanged: () => void;
  onCandidate: () => void;
  onExpired: () => void;
}

/** Benzer cevapsız sorular, en sık sorulan üstte. Gruplamayı sunucu yapar (core/question_groups.py). */
export function GroupList({ data, ...props }: { data: GroupPage } & Props) {
  const { t } = useI18n();
  if (!data.items.length) return <p className="py-4 text-muted-foreground">{t("group.empty")}</p>;
  return (
    <>
      <ol className="mt-2 divide-y">
        {data.items.map((group) => (
          <li key={`${group.question_ids.at(-1)}-${group.feedback_ids.at(-1)}`} className="py-4">
            <GroupItem group={group} {...props} />
          </li>
        ))}
      </ol>
      {data.total > data.items.length ? (
        <p className="text-sm text-muted-foreground">{t("group.more", { shown: data.items.length, total: data.total })}</p>
      ) : null}
    </>
  );
}

function GroupItem({ group, onChanged, onCandidate, onExpired }: { group: Group } & Props) {
  const { t, language } = useI18n();
  const [state, setState] = useState<"idle" | "saving" | "failed">("idle");
  const [form, setForm] = useState<"closed" | "open" | "added">("closed");

  const save = async (change: { reason?: Reason; review?: Review }) => {
    setState("saving");
    try {
      await trackGroup(group, change);
      setState("idle");
      onChanged();
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) onExpired();
      else setState("failed");
    }
  };

  return (
    <div className="space-y-2">
      <p className="text-sm text-muted-foreground">
        {t("group.count", { n: group.count })}{" "}
        <time dateTime={group.last_at}>
          {t("group.last", { date: new Date(group.last_at).toLocaleDateString(language, { dateStyle: "medium" }) })}
        </time>
      </p>
      <p className="font-semibold break-words whitespace-pre-wrap">{group.query}</p>
      <div className="flex flex-wrap items-end gap-2">
        <label className="w-56 space-y-1">
          <span className="block text-sm text-muted-foreground">{t("group.reason")}</span>
          <Select
            value={group.reason}
            disabled={state === "saving"}
            onChange={(event) => void save({ reason: event.target.value as Reason })}
          >
            {REASONS.map((reason) => (
              <option key={reason} value={reason}>
                {t(REASON_LABELS[reason])}
              </option>
            ))}
          </Select>
        </label>
        <Button variant="outline" disabled={state === "saving"} onClick={() => void save({ review: "duzeltildi" })}>
          {t("group.fixed")}
        </Button>
        {form === "closed" ? (
          <Button variant="outline" onClick={() => setForm("open")}>
            {t("candidate.make")}
          </Button>
        ) : null}
      </div>
      {state === "failed" ? (
        <p role="alert" className="text-destructive">
          {t("review.failed")}
        </p>
      ) : null}
      {form === "open" ? (
        <CandidateForm
          group={group}
          onExpired={onExpired}
          onCancel={() => setForm("closed")}
          onAdded={() => {
            setForm("added");
            onCandidate();
          }}
        />
      ) : form === "added" ? (
        <p role="status" className="text-link">
          {t("candidate.added")}
        </p>
      ) : null}
      <details>
        <summary className="flex min-h-11 cursor-pointer items-center text-link underline underline-offset-4">
          {t(group.records.length < group.count ? "group.showSome" : "group.show", { n: group.records.length })}
        </summary>
        <ul className="divide-y border-l-[3px] pl-4">
          {group.records.map((record) => (
            <li key={`${record.kind}-${record.id}`} className="space-y-2 py-3">
              {record.kind === "question" ? <QuestionItem item={record} onExpired={onExpired} /> : <FeedbackItem item={record} />}
            </li>
          ))}
        </ul>
      </details>
    </div>
  );
}
