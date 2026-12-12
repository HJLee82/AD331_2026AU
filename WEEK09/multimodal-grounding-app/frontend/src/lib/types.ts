export type Severity = "LOW" | "MED" | "HIGH";

/** Coordinates are normalized to [0, 1000] relative to the image. */
export interface BoundingBox {
  id: number;
  label: string;
  ymin: number;
  xmin: number;
  ymax: number;
  xmax: number;
  severity: Severity;
}

export type StreamStatus =
  | "idle"
  | "uploading"
  | "transcribing"
  | "analyzing"
  | "done"
  | "cancelled"
  | "error";

export type StreamEvent =
  | { type: "status"; stage: "transcribing" | "analyzing" }
  | { type: "transcript"; text: string }
  | { type: "text"; delta: string }
  | { type: "box"; box: BoundingBox }
  | { type: "error"; message: string; retryable: boolean }
  | { type: "done"; boxes: number }
  | { type: "latency"; latency: Latency };

export interface AnalyzeInput {
  image: File;
  audio?: Blob | null;
  query?: string;
}

export interface Latency {
  transcription_ms: number | null;
  ttft_ms: number | null;
  total_ms: number;
}