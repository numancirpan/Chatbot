import { MailIcon, PhoneIcon } from "lucide-react";
import { useChat } from "@/chat/ChatProvider";
import { useI18n } from "@/i18n";
import type { Contact } from "@/lib/api";
import { useProgram } from "@/lib/program";

/** Hazır sorular; basınca öğrenci yazmış gibi sorulur. Listeyi sunucu seçer (core/next_steps.py). */
export function Suggestions({ title, questions }: { title: string; questions: string[] }) {
  const { language } = useI18n();
  const { store } = useChat();
  const { program } = useProgram();
  if (!questions.length) return null;
  return (
    <section>
      <h2 className="mb-1.5 font-sans text-[0.9375rem] font-normal text-muted-foreground">{title}</h2>
      <ul className="flex flex-wrap gap-2">
        {questions.map((question) => (
          <li key={question} className="max-w-full">
            <button
              type="button"
              onClick={() => void store.send(question, language, program)}
              className="min-h-11 rounded-xl border bg-card px-3.5 py-2 text-left leading-snug transition-colors hover:bg-user-bubble"
            >
              {question}
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}

const LINK = "inline-flex min-h-11 items-center gap-2 text-link underline underline-offset-4";

/** Yanıt bulunamayınca başvurulacak birim. Bilgi resmî sayfadan okunmuştur; sayfası ve okunduğu gün de yazar. */
export function ContactCard({ contact }: { contact: Contact }) {
  const { t, language } = useI18n();
  const { unit, phone, extension, email, url, checked } = contact;
  const date = new Date(checked).toLocaleDateString(language, { dateStyle: "medium", timeZone: "UTC" });
  return (
    <section aria-label={unit} className="max-w-md rounded-xl border bg-card px-4 py-3">
      <h2 className="font-sans font-semibold">{unit}</h2>
      <ul>
        {phone ? (
          <li>
            <a href={`tel:+9${phone.replace(/\D/g, "")}`} className={LINK}>
              <PhoneIcon className="size-4.5 shrink-0" aria-hidden />
              {phone}
              {extension ? ` (${t("contact.extension", { n: extension })})` : null}
            </a>
          </li>
        ) : null}
        {email ? (
          <li>
            <a href={`mailto:${email}`} className={LINK}>
              <MailIcon className="size-4.5 shrink-0" aria-hidden />
              <span className="min-w-0 break-all">{email}</span>
            </a>
          </li>
        ) : null}
      </ul>
      <p className="text-[0.8125rem] text-muted-foreground">
        <a href={url} target="_blank" rel="noopener noreferrer" className="underline underline-offset-2">
          {t("contact.source")}
          <span className="sr-only"> ({t("sources.newTab")})</span>
        </a>
        , {t("contact.checked", { date })}
      </p>
    </section>
  );
}
