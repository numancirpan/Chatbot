import { describe, expect, it } from "vitest";
import { toQuery, UNANSWERED_VIEW } from "@/admin/question-filters";

describe("soru süzgeci", () => {
  it("cevapsızlar görünümü iki durumu ister; hepsi durum göndermez", () => {
    expect(toQuery(UNANSWERED_VIEW)).toEqual({
      statuses: ["kaynak_yok", "bolum_gerekli"],
      program: null,
      language: null,
      since: null,
      until: null,
      review: null,
      q: "",
    });
    expect(toQuery({ ...UNANSWERED_VIEW, status: "all" }).statuses).toEqual([]);
    expect(toQuery({ ...UNANSWERED_VIEW, status: "kota" }).statuses).toEqual(["kota"]);
  });

  it("gün yöneticinin saatine göre başlar ve son gün bütünüyle dahildir", () => {
    const { since, until } = toQuery({ ...UNANSWERED_VIEW, from: "2026-12-31", to: "2026-12-31" });
    expect(since).toBe(new Date(2026, 11, 31).toISOString());
    expect(until).toBe(new Date(2027, 0, 1).toISOString());
  });
});
