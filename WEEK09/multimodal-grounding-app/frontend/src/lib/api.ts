import { parseSSEStream, type SSEMessage } from "./sse";
import type { AnalyzeInput, BoundingBox, Latency, Severity, StreamEvent } from "./types";

export const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export class AnalyzeRequestError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "AnalyzeRequestError";
  }
}

const AUDIO_EXT: Record<string, string> = {
  "audio/webm": "webm",
  "audio/mp4": "m4a",
  "audio/ogg": "ogg",
  "audio/wav": "wav",
  "audio/mpeg": "mp3",
};

function audioFilename(blob: Blob): string {
  if (blob instanceof File && blob.name) return blob.name;
  const base = blob.type.split(";")[0]?.trim() ?? "";
  return `recording.${AUDIO_EXT[base] ?? "webm"}`;
}

const SEVERITIES: ReadonlySet<string> = new Set<Severity>(["LOW", "MED", "HIGH"]);

function isBoundingBox(v: unknown): v is BoundingBox {
  if (typeof v !== "object" || v === null) return false;
  const b = v as Record<string, unknown>;
  return (
    typeof b.id === "number" &&
    typeof b.label === "string" &&
    (["ymin", "xmin", "ymax", "xmax"] as const).every(
      (k) => typeof b[k] === "number" && (b[k] as number) >= 0 && (b[k] as number) <= 1000,
    ) &&
    typeof b.severity === "string" &&
    SEVERITIES.has(b.severity)
  );
}

function toStreamEvent(msg: SSEMessage): StreamEvent | null {
  let payload: unknown;
  try {
    payload = JSON.parse(msg.data);
  } catch {
    return null;
  }
  const p = payload as Record<string, unknown>;
  switch (msg.event) {
    case "text":
      return typeof p.delta === "string" ? { type: "text", delta: p.delta } : null;
    case "box":
      return isBoundingBox(p) ? { type: "box", box: p } : null;
    case "transcript":
      return typeof p.text === "string" ? { type: "transcript", text: p.text } : null;
    case "status":
      return p.stage === "transcribing" || p.stage === "analyzing" ? { type: "status", stage: p.stage } : null;
    case "error":
      return {
        type: "error",
        message: typeof p.message === "string" ? p.message : "Unknown error",
        retryable: p.retryable === true,
      };
    case "done":
      return { type: "done", boxes: typeof p.boxes === "number" ? p.boxes : 0 };

    case "latency":
      return typeof p.total_ms === "number"
        ? { type: "latency", latency: p as unknown as Latency }
        : null;
    default:
      return null;
  }
}

async function extractErrorMessage(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: unknown };
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail
        .map((d) => (typeof d === "object" && d && "msg" in d ? String((d as { msg: unknown }).msg) : ""))
        .filter(Boolean)
        .join("; ");
    }
  } catch {
    /* non-JSON body */
  }
  return `Request failed (${res.status})`;
}

export async function* streamAnalysis(
  input: AnalyzeInput,
  signal: AbortSignal,
): AsyncGenerator<StreamEvent, void, undefined> {
  const form = new FormData();
  form.append("image", input.image, input.image.name);
  if (input.audio) form.append("audio", input.audio, audioFilename(input.audio));
  const query = input.query?.trim();
  if (query) form.append("query", query);

  const res = await fetch(`${API_BASE_URL}/api/v1/analyze`, {
    method: "POST",
    body: form,
    signal,
    headers: { Accept: "text/event-stream" },
    cache: "no-store",
  });
  if (!res.ok || !res.body) {
    throw new AnalyzeRequestError(await extractErrorMessage(res), res.status);
  }

  for await (const msg of parseSSEStream(res.body)) {
    const event = toStreamEvent(msg);
    if (event) yield event;
  }
}
