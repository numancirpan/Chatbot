import { ChevronRightIcon } from "lucide-react";
import { useChat } from "@/chat/ChatProvider";
import { CampusScene } from "@/components/CampusScene";
import { Composer, ComposerNote } from "@/components/Composer";
import { Header } from "@/components/Header";
import { site } from "@/config/site";
import { useI18n } from "@/i18n";
import { useProgram } from "@/lib/program";
import { useMediaQuery } from "@/lib/use-media-query";

/** Boş sohbet: tanıtım, yazı alanı ve örnek sorular. Mobilde yazı alanı altta sabit durur. */
export function Welcome() {
  const { t, pick, language } = useI18n();
  const { store } = useChat();
  const { program } = useProgram();
  const wide = useMediaQuery("(min-width: 768px)");

  return (
    <main className="flex h-full min-h-0 flex-col">
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="relative overflow-hidden bg-hero text-hero-foreground md:h-[clamp(24rem,56vh,31rem)]">
          <div className="relative z-10">
            <Header onHero />
          </div>
          <div className="relative z-10 space-y-2.5 px-5 pt-5 pb-1.5 md:px-[8%] md:pt-8">
            <h1 className="max-w-3xl text-[2rem] leading-[1.12] font-bold text-balance md:text-5xl">{pick(site.welcome.title)}</h1>
            <p className="max-w-xl text-hero-muted md:text-xl">{pick(site.welcome.body)}</p>
          </div>
          <div className="md:absolute md:inset-x-0 md:bottom-0">
            <CampusScene wide={wide} />
          </div>
        </div>
        {wide ? <Composer first className="relative z-10 mx-[8%] -mt-9 border-transparent shadow-lg dark:border-border" /> : null}
        <section className="px-5 pt-4 md:px-[8%] md:pt-6 md:pb-6">
          <h2 className="mb-1 font-sans text-[0.9375rem] font-semibold text-muted-foreground md:mb-3 md:text-base">
            {t("welcome.questions")}
          </h2>
          <ul className="max-md:divide-y md:grid md:grid-cols-2 md:gap-3.5 lg:grid-cols-3">
            {site.sampleQuestions.map(({ topic, question }) => (
              <li key={question.tr}>
                <button
                  type="button"
                  onClick={() => void store.send(pick(question), language, program)}
                  className="flex min-h-13 w-full items-center gap-2.5 py-2 text-left leading-snug hover:text-link md:h-full md:min-h-23 md:flex-col md:items-start md:gap-1.5 md:rounded-xl md:border md:bg-card md:px-4 md:py-3.5 md:hover:border-link"
                >
                  <span className="text-sm font-semibold text-link max-md:hidden">{pick(topic)}</span>
                  <span className="min-w-0 flex-1">{pick(question)}</span>
                  <ChevronRightIcon className="size-4.5 shrink-0 text-link md:hidden" aria-hidden />
                </button>
              </li>
            ))}
          </ul>
          {wide ? (
            <div className="pt-5">
              <ComposerNote />
            </div>
          ) : null}
        </section>
      </div>
      {wide ? null : (
        <div className="shrink-0 space-y-2 px-3.5 pt-2.5 pb-[max(0.875rem,env(safe-area-inset-bottom))]">
          <Composer first />
          <ComposerNote />
        </div>
      )}
    </main>
  );
}
