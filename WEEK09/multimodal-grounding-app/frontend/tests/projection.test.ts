import { describe, expect, it } from "vitest";
import { mapBoxToRendered } from "../src/lib/geometry";

describe("Test 5: coordinate projection", () => {
  it("maps [100,200,500,600] on 1000x1000 shown at 500x500 to [50,100,250,300]", () => {
    const box = { id: 1, label: "x", severity: "LOW" as const, ymin: 100, xmin: 200, ymax: 500, xmax: 600 };
    const r = mapBoxToRendered(box, { width: 1000, height: 1000 }, { width: 500, height: 500 });

    expect([r.y, r.x, r.y + r.height, r.x + r.width]).toEqual([50, 100, 250, 300]);
  });
});
