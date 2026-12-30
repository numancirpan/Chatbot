import type { CSSProperties } from "react";
import { ComposerNote } from "@/components/Composer";
import { sampleQuestionsFor, site } from "@/config/site";
import { useI18n } from "@/i18n";
import { useProgram } from "@/lib/program";

const order = (n: number) => ({ "--n": n }) as CSSProperties;

/** Soru ekranının başlığı; altında yazı alanı durur (ChatScreen). */
export function WelcomeTitle() {
  const { pick } = useI18n();
  return (
    <div data-fade className="relative w-full max-w-220 px-4.5 pt-[clamp(1.25rem,8vh,6.5rem)] pb-6.5 text-center text-hero-foreground">
      <h1 className="rise text-[clamp(2rem,5vw,3.125rem)] leading-[1.12] font-bold text-balance">{pick(site.welcome.title)}</h1>
      <p className="rise mx-auto mt-2.5 max-w-[46ch] text-balance text-hero-muted" style={order(1)}>
        {pick(site.welcome.body)}
      </p>
    </div>
  );
}

/** Seçili bölümün örnek soruları ve not; altındaki boşluk manzaranın yeridir. */
export function WelcomeQuestions({ onAsk }: { onAsk: (question: string) => void }) {
  const { t, pick } = useI18n();
  const { program } = useProgram();
  return (
    <div data-fade className="relative w-full max-w-220 px-3.5 pt-3.5 pb-[calc(var(--scene)+0.5rem)] text-hero-muted">
      <ul aria-label={t("welcome.questions")} className="flex flex-wrap justify-center gap-2 pb-4">
        {sampleQuestionsFor(program).map(({ question }, index) => (
          // Telefonda üç soru: dördüncüsü manzarayı ekranın dışına iterdi.
          <li key={question.tr} className="rise max-w-full nth-[n+4]:max-md:hidden" style={order(index + 3)}>
            <button
              type="button"
              onClick={() => onAsk(pick(question))}
              className="min-h-11 rounded-xl border border-white/30 bg-white/10 px-3.5 py-2 text-left leading-snug text-hero-foreground transition-[background-color,scale] hover:bg-white/20 active:scale-96 max-md:text-[0.9375rem]"
            >
              {pick(question)}
            </button>
          </li>
        ))}
      </ul>
      <ComposerNote />
    </div>
  );
}
