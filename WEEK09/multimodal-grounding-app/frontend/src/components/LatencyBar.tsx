import type { Latency } from "@/lib/types";

const fmt = (ms: number | null) => (ms === null ? "—" : `${ms} ms`);

export function LatencyBar({ latency }: { latency: Latency | null }) {
  if (!latency) return null;
  const items = [
    ["🎙️ Transcription", latency.transcription_ms],
    ["⚡ TTFT", latency.ttft_ms],
    ["⏱️ Total", latency.total_ms],
  ] as const;
  return (
    <div className="flex gap-4 rounded-lg border px-4 py-2 text-sm font-mono">
      {items.map(([label, ms]) => (
        <span key={label}>{label}: <b>{fmt(ms)}</b></span>
      ))}
    </div>
  );
}