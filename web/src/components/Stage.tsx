import { Component, createRef, type ReactNode } from "react";
import { Building } from "@/components/Building";
import { canAnimate } from "@/lib/motion";

// Soru ekranı ile sohbet arasındaki geçişin tamamı burada. Yalnızca transform ve opacity değişir.
//
// Yöntem: React ekranı değiştirmeden hemen önce parçaların yeri ölçülür, değiştirdikten sonra yeni
// yerleri ölçülür ve her parça eski yerinden yenisine kaydırılır. "Değişimden hemen önce" anını React
// yalnızca sınıf bileşeninde verir (getSnapshotBeforeUpdate); bu dosya o yüzden sınıf.
//
// Ölçülen parçalar, bileşenlerdeki işaretlerden bulunur:
//   data-fade      başlık, örnek sorular ve alt not      data-composer  soru kutusu
//   data-sky       gökyüzü                               data-layer     tepeler, ağaçlar ve bina
//   data-house     manzaradaki bina                      data-avatar    yanıtın yanındaki simge
//   data-log       sohbetin mesajları

/** Soru gönderilince başlık ve örnek soruların sönmesi; sohbet düzeni bundan sonra gelir. */
export const LEAVE_MS = 130;
const MOVE_MS = 420;
const FLIGHT_MS = 480;
const SLIDE = "cubic-bezier(.45,.05,.2,1)";
const FLIGHT = "cubic-bezier(.5,0,.15,1)";

interface Props {
  screen: "home" | "chat";
  /** Soru gönderildi, karşılama ekranı kapanmak üzere. */
  leaving: boolean;
  chatId: string;
  className?: string;
  children: ReactNode;
}

interface Snapshot {
  composerTop: number;
  house: DOMRect | null;
  avatar: DOMRect | null;
  layers: Map<Element, string>;
  sky: string;
}

/** Bir kutuyu, sol üst köşesi sabit dönüşümle başka bir kutunun yerine ve boyuna getirir. */
const onto = (from: DOMRect, to: DOMRect) =>
  `translate(${to.left - from.left}px, ${to.top - from.top}px) scale(${to.width / from.width})`;

export class Stage extends Component<Props> {
  private root = createRef<HTMLElement>();
  private flight = createRef<HTMLDivElement>();
  private playing: Animation[] = [];

  private find = (name: string) => this.root.current?.querySelector<HTMLElement>(`[data-${name}]`) ?? null;
  private all = (name: string) => [...(this.root.current?.querySelectorAll<HTMLElement>(`[data-${name}]`) ?? [])];

  /** Son yanıtın binası; ekranda görünmüyorsa (yukarı kaydırılmışsa) null. */
  private avatar(): SVGElement | null {
    const icon = this.all("avatar").at(-1)?.querySelector("svg");
    const log = this.find("log");
    if (!icon || !log) return null;
    const [box, view] = [icon.getBoundingClientRect(), log.getBoundingClientRect()];
    return box.top >= view.top && box.bottom <= view.bottom ? icon : null;
  }

  private play(element: Element | null, frames: Keyframe[], options: KeyframeAnimationOptions) {
    if (element) this.playing.push(element.animate(frames, options));
  }

  private cancel() {
    this.playing.forEach((animation) => animation.cancel());
    this.playing = [];
  }

  override getSnapshotBeforeUpdate(previous: Props): Snapshot | null {
    if (previous.screen === this.props.screen || !canAnimate()) return null;
    // Önceki geçiş bitmeden dönülürse parçalar o an bulundukları yerden devam eder.
    const sky = this.find("sky");
    return {
      composerTop: this.find("composer")?.getBoundingClientRect().top ?? 0,
      house: this.find("house")?.getBoundingClientRect() ?? null,
      avatar: this.avatar()?.getBoundingClientRect() ?? null,
      layers: new Map(this.all("layer").map((layer) => [layer, getComputedStyle(layer).transform])),
      sky: sky ? getComputedStyle(sky).opacity : "1",
    };
  }

  override componentDidUpdate(previous: Props, _state: unknown, before: Snapshot | null) {
    if (before) {
      this.cancel();
      this.move(before);
    } else if (this.props.leaving !== previous.leaving) {
      this.cancel();
      if (this.props.leaving && canAnimate())
        for (const element of this.all("fade"))
          this.play(element, [{ opacity: 1 }, { opacity: 0, transform: "translateY(-10px)" }], {
            duration: LEAVE_MS + 10,
            easing: "ease-in",
            fill: "forwards",
          });
    } else if (this.props.chatId !== previous.chatId && this.props.screen === "chat" && canAnimate()) {
      this.play(this.find("log"), [{ opacity: 0, transform: "translateY(10px)" }, { opacity: 1, transform: "none" }], {
        duration: 240,
        easing: "ease-out",
      });
    }
  }

  override componentWillUnmount() {
    this.cancel();
  }

  private move(before: Snapshot) {
    const toChat = this.props.screen === "chat";
    const composer = this.find("composer");
    if (composer) {
      const shift = before.composerTop - composer.getBoundingClientRect().top;
      this.play(composer, [{ transform: `translateY(${shift}px)` }, { transform: "none" }], { duration: MOVE_MS, easing: SLIDE });
    }
    this.play(this.find("sky"), [{ opacity: before.sky }, { opacity: toChat ? 0 : 1 }], { duration: 380, easing: "ease-out" });

    const house = this.find("house");
    // Bina yalnızca yeni sorulan sorunun simgesine uçar; eski sohbet açılınca manzarayla birlikte batar.
    const target = toChat ? this.flightTarget() : null;
    const returning = !toChat && before.avatar;
    for (const [layer, from] of before.layers) {
      if (returning && layer.getAttribute("data-layer") === "house") continue;
      this.play(layer, [{ transform: from }, { transform: toChat ? "translateY(100%)" : "none" }], {
        duration: MOVE_MS,
        easing: "ease-in-out",
      });
    }
    if (house && target && before.house) this.flyTo(target, house, before.house);
    if (house && returning)
      this.play(house, [{ transform: onto(house.getBoundingClientRect(), before.avatar!) }, { transform: "none" }], {
        duration: FLIGHT_MS,
        easing: FLIGHT,
      });
  }

  private flightTarget(): SVGElement | null {
    const icon = this.avatar();
    return icon?.classList.contains("is-searching") ? icon : null;
  }

  /** Mesajlar kendi alanının dışına taşamadığı için uçan bina ayrı bir kopyadır; varınca asıl simge görünür. */
  private flyTo(icon: SVGElement, house: HTMLElement, from: DOMRect) {
    const flight = this.flight.current!;
    const frame = this.root.current!.getBoundingClientRect();
    const to = icon.getBoundingClientRect();
    flight.style.left = `${to.left - frame.left}px`;
    flight.style.top = `${to.top - frame.top}px`;
    flight.style.width = `${to.width}px`;
    this.play(
      flight,
      [
        { opacity: 1, transform: onto(to, from) },
        { opacity: 1, transform: "none" },
      ],
      { duration: FLIGHT_MS, easing: FLIGHT },
    );
    for (const hidden of [icon, house]) this.play(hidden, [{ opacity: 0 }, { opacity: 0 }], { duration: FLIGHT_MS });
  }

  override render() {
    return (
      <main ref={this.root} className={this.props.className}>
        {this.props.children}
        <div ref={this.flight} aria-hidden className="pointer-events-none absolute top-0 left-0 z-20 w-0 origin-top-left opacity-0">
          <Building />
        </div>
      </main>
    );
  }
}
