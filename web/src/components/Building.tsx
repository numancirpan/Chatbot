import type { CSSProperties } from "react";
import { cn } from "@/lib/utils";

// Fakülte binası: karşılama manzarasında, yanıtların yanındaki simgede ve logo yerinde aynı çizim.
// Pencerelerin yanması index.css'teki .building kurallarında; renkler ayar dosyasından gelir.
const WINDOWS = [
  [14, 23],
  [24, 23],
  [34, 23],
  [44, 23],
  [14, 34],
  [44, 34],
] as const;

export const WINDOW_COUNT = WINDOWS.length;

/** lit: ışığı yanan pencere sayısı. searching: pencereler sırayla yanıp söner. */
export function Building({ lit = WINDOW_COUNT, searching = false }: { lit?: number; searching?: boolean }) {
  return (
    <svg viewBox="0 0 64 48" aria-hidden="true" className={cn("building block w-full", searching && "is-searching")}>
      <path d="M5 16 32 3l27 13v3H5z" fill="var(--scene-roof)" />
      <path d="M9 19h46v27H9z" fill="var(--scene-wall)" />
      {WINDOWS.map(([x, y], index) => (
        <rect
          key={index}
          x={x}
          y={y}
          width="6"
          height="7"
          fill="var(--scene-window)"
          data-lit={index < lit}
          style={{ "--i": index } as CSSProperties}
        />
      ))}
      <path d="M27 34h10v12H27z" fill="var(--scene-window)" />
    </svg>
  );
}

/** Turkuaz karedeki bina: yanıtın simgesi ve logo dosyası yoksa logo. state: aranıyor, hata ya da durağan. */
export function BuildingIcon({ state = "idle", className }: { state?: "idle" | "searching" | "error"; className?: string }) {
  return (
    <div
      aria-hidden
      className={cn("grid size-9.5 shrink-0 place-items-center rounded-xl bg-[var(--scene-ground)]", state === "error" && "shake", className)}
    >
      <div className="w-[79%]">
        <Building searching={state === "searching"} lit={state === "error" ? 0 : WINDOW_COUNT} />
      </div>
    </div>
  );
}
