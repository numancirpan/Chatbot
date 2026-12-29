import { createContext, use, useMemo, useState, type ReactNode } from "react";
import { openPrograms, site } from "@/config/site";
import { readItem, writeItem } from "@/lib/storage";

/** Bu tarayıcıda daha önce seçilen bölüm; yoksa ya da listeden kalkmışsa ayar dosyasındaki varsayılan. */
export function initialProgram(): string {
  const saved = readItem("bolum");
  return openPrograms.some((program) => program.value === saved) ? saved! : site.defaultProgram;
}

const ProgramContext = createContext<{ program: string; setProgram: (value: string) => void } | null>(null);

export function ProgramProvider({ children }: { children: ReactNode }) {
  const [program, setProgram] = useState(initialProgram);
  const value = useMemo(
    () => ({
      program,
      setProgram: (next: string) => {
        writeItem("bolum", next); // yalnızca öğrenci seçince saklanır; yoksa varsayılan değişince o gelir
        setProgram(next);
      },
    }),
    [program],
  );
  return <ProgramContext value={value}>{children}</ProgramContext>;
}

export function useProgram() {
  const context = use(ProgramContext);
  if (!context) throw new Error("useProgram, ProgramProvider içinde kullanılmalı");
  return context;
}
