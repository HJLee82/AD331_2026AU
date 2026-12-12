import type { BoundingBox } from "./types";

export interface Size {
  width: number;
  height: number;
}

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export const NORMALIZED_MAX = 1000;

/**
 * Map a [0, 1000]-normalized box into rendered CSS pixels.
 *
 *   normalized  ──(× natural / 1000)──▶  natural image px
 *   natural px  ──(× rendered / natural)──▶  on-screen CSS px
 *
 * x and y are scaled independently, so this stays correct even if the element
 * were stretched non-uniformly.
 */
export function mapBoxToRendered(box: BoundingBox, natural: Size, rendered: Size): Rect {
  const sx = rendered.width / natural.width;
  const sy = rendered.height / natural.height;
  const nx = (v: number) => (v / NORMALIZED_MAX) * natural.width;
  const ny = (v: number) => (v / NORMALIZED_MAX) * natural.height;

  const x = nx(box.xmin) * sx;
  const y = ny(box.ymin) * sy;
  return {
    x,
    y,
    width: nx(box.xmax) * sx - x,
    height: ny(box.ymax) * sy - y,
  };
}

/** Inverse mapping for hit-testing pointer positions. */
export function renderedPointToNormalized(px: number, py: number, rendered: Size): { x: number; y: number } {
  return {
    x: (px / rendered.width) * NORMALIZED_MAX,
    y: (py / rendered.height) * NORMALIZED_MAX,
  };
}

/** Smallest box containing the point wins, so nested boxes stay selectable. */
export function hitTest(boxes: readonly BoundingBox[], x: number, y: number): BoundingBox | null {
  let best: BoundingBox | null = null;
  let bestArea = Infinity;
  for (const b of boxes) {
    if (x >= b.xmin && x <= b.xmax && y >= b.ymin && y <= b.ymax) {
      const area = (b.xmax - b.xmin) * (b.ymax - b.ymin);
      if (area < bestArea) {
        best = b;
        bestArea = area;
      }
    }
  }
  return best;
}
