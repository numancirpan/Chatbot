import { Tabs as Radix } from "radix-ui";
import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";

// shadcn/ui sekmeleri (Radix Tabs): ok tuşlarıyla gezilir, seçili olmayan sekmenin içeriği sayfada durmaz.
export const Tabs = Radix.Root;

/** Dar ekranda sekmeler sığmazsa ikinci satıra iner; yana kayan şeritte son sekme görünmeden kalırdı. */
export function TabsList({ className, ...props }: ComponentProps<typeof Radix.List>) {
  return <Radix.List className={cn("flex flex-wrap border-b", className)} {...props} />;
}

export function TabsTrigger({ className, ...props }: ComponentProps<typeof Radix.Trigger>) {
  return (
    <Radix.Trigger
      className={cn(
        "h-12 shrink-0 border-b-[3px] border-transparent px-1.5 text-[0.9375rem] font-semibold whitespace-nowrap text-muted-foreground hover:text-foreground focus-visible:-outline-offset-2 data-[state=active]:border-link data-[state=active]:text-foreground sm:px-5 sm:text-base",
        className,
      )}
      {...props}
    />
  );
}

export function TabsContent({ className, ...props }: ComponentProps<typeof Radix.Content>) {
  return <Radix.Content className={cn("pt-6", className)} {...props} />;
}
