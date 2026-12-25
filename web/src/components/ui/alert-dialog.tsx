import { AlertDialog as Primitive } from "radix-ui";
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";

interface Props {
  trigger: ReactNode;
  title: string;
  body: string;
  cancel: string;
  confirm: string;
  onConfirm: () => void;
}

/** Geri alınamayan işlemlerden önce onay ister (shadcn/ui alert-dialog, tek kullanımlık biçimiyle). */
export function ConfirmDialog({ trigger, title, body, cancel, confirm, onConfirm }: Props) {
  return (
    <Primitive.Root>
      <Primitive.Trigger asChild>{trigger}</Primitive.Trigger>
      <Primitive.Portal>
        <Primitive.Overlay className="fixed inset-0 z-[60] bg-black/50 data-[state=open]:animate-in data-[state=open]:fade-in-0" />
        <Primitive.Content className="fixed top-1/2 left-1/2 z-[70] w-[min(26rem,calc(100vw-2rem))] -translate-1/2 rounded-2xl border bg-card p-5 shadow-xl">
          <Primitive.Title className="text-lg font-bold">{title}</Primitive.Title>
          <Primitive.Description className="mt-2 break-words text-muted-foreground">{body}</Primitive.Description>
          <div className="mt-5 flex justify-end gap-2">
            <Primitive.Cancel asChild>
              <Button variant="outline">{cancel}</Button>
            </Primitive.Cancel>
            <Primitive.Action asChild>
              <Button variant="destructive" onClick={onConfirm}>
                {confirm}
              </Button>
            </Primitive.Action>
          </div>
        </Primitive.Content>
      </Primitive.Portal>
    </Primitive.Root>
  );
}
