"use client";

import { useEffect, useRef, useState, type PointerEvent } from "react";

import { hitTest, mapBoxToRendered, renderedPointToNormalized, type Rect, type Size } from "@/lib/geometry";
import type { BoundingBox, Severity } from "@/lib/types";

export const SEVERITY_COLORS: Record<Severity, string> = {
  LOW: "#16a34a",
  MED: "#d97706",
  HIGH: "#dc2626",
};

const LABEL_FONT = "600 12px ui-sans-serif, system-ui, -apple-system, sans-serif";
const LABEL_HEIGHT = 20;
const LABEL_PAD_X = 6;

function withAlpha(hex: string, alpha: number): string {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
}

function drawBox(
  ctx: CanvasRenderingContext2D,
  box: BoundingBox,
  rect: Rect,
  bounds: Size,
  opts: { active: boolean; dimmed: boolean },
): void {
  const color = SEVERITY_COLORS[box.severity];
  const lineWidth = opts.active ? 3 : 2;

  ctx.save();
  ctx.globalAlpha = opts.dimmed ? 0.35 : 1;

  ctx.fillStyle = withAlpha(color, opts.active ? 0.2 : 0.08);
  ctx.fillRect(rect.x, rect.y, rect.width, rect.height);
  ctx.lineWidth = lineWidth;
  ctx.strokeStyle = color;
  ctx.strokeRect(rect.x, rect.y, rect.width, rect.height);

  // Label chip: above the box, or tucked inside its top edge when there's no room.
  ctx.font = LABEL_FONT;
  const text = `${box.id} · ${box.label}`;
  const chipW = Math.min(ctx.measureText(text).width + LABEL_PAD_X * 2, bounds.width);
  const chipX = Math.max(0, Math.min(rect.x - lineWidth / 2, bounds.width - chipW));
  const above = rect.y - LABEL_HEIGHT - lineWidth / 2;
  const chipY = above >= 0 ? above : Math.min(rect.y, bounds.height - LABEL_HEIGHT);

  ctx.fillStyle = color;
  ctx.fillRect(chipX, chipY, chipW, LABEL_HEIGHT);
  ctx.beginPath();
  ctx.rect(chipX, chipY, chipW, LABEL_HEIGHT);
  ctx.clip();
  ctx.fillStyle = "#fff";
  ctx.textBaseline = "middle";
  ctx.fillText(text, chipX + LABEL_PAD_X, chipY + LABEL_HEIGHT / 2);
  ctx.restore();
}

interface GroundingCanvasProps {
  src: string;
  alt?: string;
  boxes: readonly BoundingBox[];
  activeBoxId: number | null;
  onActiveBoxChange: (id: number | null) => void;
}

/**
 * Renders the image at its natural aspect ratio and overlays a HiDPI canvas
 * sized exactly to the rendered <img>. Re-draws on box arrival, resize and hover.
 * Parent should key this component by `src` so state resets per image.
 */
export function GroundingCanvas({ src, alt = "Uploaded image", boxes, activeBoxId, onActiveBoxChange }: GroundingCanvasProps) {
  const imgRef = useRef<HTMLImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [natural, setNatural] = useState<Size | null>(null);
  const [rendered, setRendered] = useState<Size | null>(null);
  const [dpr, setDpr] = useState(1);

  // Track the <img>'s rendered CSS size (responsive layout, window resize, sidebar toggles…).
  useEffect(() => {
    const img = imgRef.current;
    if (!img) return;
    const ro = new ResizeObserver(([entry]) => {
      if (!entry) return;
      const { width, height } = entry.contentRect;
      setRendered((prev) => (prev && prev.width === width && prev.height === height ? prev : { width, height }));
    });
    ro.observe(img);
    return () => ro.disconnect();
  }, []);

  // Track devicePixelRatio (browser zoom, moving the window between displays).
  useEffect(() => {
    const update = () => setDpr(window.devicePixelRatio || 1);
    update();
    const mq = window.matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`);
    mq.addEventListener("change", update);
    return () => mq.removeEventListener("change", update);
  }, [dpr]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !natural || !rendered || rendered.width === 0) return;

    const w = Math.round(rendered.width * dpr);
    const h = Math.round(rendered.height * dpr);
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    canvas.style.width = `${rendered.width}px`;
    canvas.style.height = `${rendered.height}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rendered.width, rendered.height);

    // Active box is drawn last so it sits on top.
    const ordered =
      activeBoxId === null ? boxes : [...boxes.filter((b) => b.id !== activeBoxId), ...boxes.filter((b) => b.id === activeBoxId)];
    for (const box of ordered) {
      drawBox(ctx, box, mapBoxToRendered(box, natural, rendered), rendered, {
        active: box.id === activeBoxId,
        dimmed: activeBoxId !== null && box.id !== activeBoxId,
      });
    }
  }, [boxes, natural, rendered, dpr, activeBoxId]);

  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!rendered) return;
    const r = e.currentTarget.getBoundingClientRect();
    const p = renderedPointToNormalized(e.clientX - r.left, e.clientY - r.top, rendered);
    const hit = hitTest(boxes, p.x, p.y);
    const id = hit?.id ?? null;
    if (id !== activeBoxId) onActiveBoxChange(id);
  };

  return (
    <div className="panel canvas-panel">
      <div className="canvas-frame" onPointerMove={onPointerMove} onPointerLeave={() => onActiveBoxChange(null)}>
        {/* eslint-disable-next-line @next/next/no-img-element -- blob: URL, next/image adds nothing here */}
        <img
          ref={imgRef}
          src={src}
          alt={alt}
          className="canvas-image"
          draggable={false}
          onLoad={(e) => {
            const { naturalWidth, naturalHeight } = e.currentTarget;
            setNatural({ width: naturalWidth, height: naturalHeight });
          }}
        />
        <canvas ref={canvasRef} className="canvas-overlay" aria-hidden />
      </div>

      {natural && (
        <p className="muted canvas-meta">
          {natural.width}×{natural.height}px · {boxes.length} detection{boxes.length === 1 ? "" : "s"}
        </p>
      )}

      {boxes.length > 0 && (
        <ul className="detections" aria-label="Detections">
          {boxes.map((b) => (
            <li key={b.id}>
              <button
                type="button"
                className={`detection${b.id === activeBoxId ? " is-active" : ""}`}
                onMouseEnter={() => onActiveBoxChange(b.id)}
                onMouseLeave={() => onActiveBoxChange(null)}
                onFocus={() => onActiveBoxChange(b.id)}
                onBlur={() => onActiveBoxChange(null)}
              >
                <span className="swatch" style={{ background: SEVERITY_COLORS[b.severity] }} aria-hidden />
                <span className="detection-label">
                  {b.id}. {b.label}
                </span>
                <span className={`badge badge-${b.severity.toLowerCase()}`}>{b.severity}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
