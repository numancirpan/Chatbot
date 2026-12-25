import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

/** Yan yana sayı kutuları. Sütun sayısını kullanan yer className ile verir. */
export function Figures({ className, children }: { className?: string; children: ReactNode }) {
  return <dl className={cn("grid gap-px overflow-hidden rounded-xl border bg-border", className)}>{children}</dl>;
}

export function Figure({ label, children, className }: { label: string; children: ReactNode; className?: string }) {
  return (
    <div className={cn("bg-card px-4 py-3", className)}>
      <dt className="text-sm text-muted-foreground">{label}</dt>
      <dd className="font-semibold break-words">{children}</dd>
    </div>
  );
}
