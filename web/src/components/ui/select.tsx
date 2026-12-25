import { ChevronDownIcon } from "lucide-react";
import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";

// Yerel <select>: telefonda cihazın kendi listesi açılır, klavye ve ekran okuyucu ek kod istemez.
export function Select({ className, ...props }: ComponentProps<"select">) {
  return (
    <span className="relative block">
      <select
        className={cn(
          "h-11 w-full cursor-pointer appearance-none truncate rounded-xl border border-muted-foreground/60 bg-card pr-9 pl-3",
          className,
        )}
        {...props}
      />
      <ChevronDownIcon className="pointer-events-none absolute top-3 right-2.5 size-5 text-muted-foreground" aria-hidden />
    </span>
  );
}
