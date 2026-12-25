import { describe, expect, it } from "vitest";
import { axisMax, lastDays, total } from "@/admin/daily";

const now = Date.parse("2026-03-01T00:30:00Z");

describe("günlük sayılar", () => {
  it("kayıt olmayan günleri 0 ile tamamlar ve aralık dışını almaz", () => {
    const days = lastDays(
      [
        { day: "2026-01-30", up: 9, down: 9 }, // 31 gün önce
        { day: "2026-01-31", up: 2, down: 0 },
        { day: "2026-03-01", up: 0, down: 1 },
      ],
      30,
      now,
    );
    expect(days).toHaveLength(30);
    expect(days[0]).toEqual({ day: "2026-01-31", up: 2, down: 0 });
    expect(days[1]).toEqual({ day: "2026-02-01", up: 0, down: 0 });
    expect(days.at(-1)).toEqual({ day: "2026-03-01", up: 0, down: 1 });
    expect(total(days)).toEqual({ up: 2, down: 1 });
  });

  it("bilgisayarın saati gerideyse son kayıt yine görünür", () => {
    expect(lastDays([{ day: "2026-03-02", up: 1, down: 0 }], 30, now).at(-1)).toEqual({ day: "2026-03-02", up: 1, down: 0 });
  });

  it.each([
    [0, 1],
    [1, 1],
    [3, 5],
    [10, 10],
    [11, 20],
    [60, 100],
  ])("eksen en büyük sayıyı kapsar (%i -> %i)", (value, expected) => {
    expect(axisMax([{ day: "2026-03-01", up: value, down: 0 }])).toBe(expected);
  });
});
