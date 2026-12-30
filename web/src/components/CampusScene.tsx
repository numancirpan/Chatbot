import type { CSSProperties } from "react";
import { Building } from "@/components/Building";
import { cn } from "@/lib/utils";

// Karşılama ekranının manzarası. Renkleri ayar dosyasından gelir; başka üniversitede kendiliğinden uyar.
// Her katman ayrı durur, çünkü sohbete geçerken Stage onları tek tek hareket ettirir (data-layer).
const delay = (ms: number) => ({ animationDelay: `${ms}ms` }) as CSSProperties;

function Hill({ path, fill, wait }: { path: string; fill: string; wait: number }) {
  return (
    <svg viewBox="0 0 800 240" preserveAspectRatio="none" className="hill-in absolute inset-0 size-full" style={delay(wait)}>
      <path d={path} fill={`var(${fill})`} />
    </svg>
  );
}

function Tree({ className }: { className: string }) {
  return (
    <svg viewBox="0 0 30 50" className={cn("hill-in absolute", className)} style={delay(260)}>
      <path d="M15 26v22" stroke="var(--scene-wall)" strokeWidth="3" strokeLinecap="round" />
      <ellipse cx="15" cy="18" rx="12" ry="16" fill="var(--scene-tree)" />
    </svg>
  );
}

/** hidden: sohbet ekranında tepeler ekranın altına inmiş, gökyüzü sönmüş durur. */
export function CampusScene({ lit, hidden }: { lit: number; hidden: boolean }) {
  // translate-y-full olmaz: Tailwind onu "translate" özelliğiyle yazar, Stage ise "transform" ile oynatır; ikisi toplanırdı.
  const layer = cn("absolute inset-0", hidden && "transform-[translateY(100%)]");
  return (
    <div aria-hidden className="pointer-events-none absolute inset-0 overflow-hidden">
      <div data-sky className={cn("absolute inset-0 bg-hero", hidden && "opacity-0")} />
      <div className="absolute inset-x-0 bottom-0 h-(--scene)">
        <div data-layer className={layer}>
          <Hill path="M0 90C100 40 210 30 330 70S580 0 680 20s90 30 120 26V240H0z" fill="--scene-far" wait={0} />
        </div>
        <div data-layer className={layer}>
          <Hill path="M0 130C140 80 260 84 400 104S640 70 800 96V240H0z" fill="--scene-mid" wait={80} />
        </div>
        <div data-layer className={layer}>
          <Tree className="bottom-[23%] left-[16%] h-[34%]" />
          <Tree className="right-[12%] bottom-[26%] h-[27%]" />
        </div>
        <div data-layer="house" className={layer}>
          <div data-house className="absolute bottom-[24.5%] left-[calc(50%-var(--house)/2)] w-(--house) origin-top-left">
            <div className="hill-in" style={delay(200)}>
              <Building lit={lit} />
            </div>
          </div>
        </div>
        <div data-layer className={layer}>
          <Hill path="M0 188c110-28 230-24 400-14s280 6 400-14V240H0z" fill="--scene-ground" wait={160} />
        </div>
      </div>
    </div>
  );
}
