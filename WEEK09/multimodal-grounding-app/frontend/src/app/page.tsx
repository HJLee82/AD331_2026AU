"use client";

import { useCallback, useState } from "react";

import { GroundingCanvas, SEVERITY_COLORS } from "@/components/GroundingCanvas";
import { MediaUploader } from "@/components/MediaUploader";
import { StreamingConsole } from "@/components/StreamingConsole";
import { useGroundingStream } from "@/hooks/useGroundingStream";
import { useObjectUrl } from "@/hooks/useObjectUrl";
import type { Severity } from "@/lib/types";
import { LatencyBar } from "@/components/LatencyBar";

export default function Page() {
  const [image, setImage] = useState<File | null>(null);
  const imageUrl = useObjectUrl(image);
  const [activeBoxId, setActiveBoxId] = useState<number | null>(null);
  const stream = useGroundingStream();
  const { reset } = stream;

  const handleImageChange = useCallback(
    (file: File | null) => {
      setImage(file);
      setActiveBoxId(null);
      reset();
    },
    [reset],
  );

  return (
    <main className="layout">
      <header className="app-header">
        <h1>Visual Grounding Console</h1>
        <ul className="legend" aria-label="Severity legend">
          {(Object.keys(SEVERITY_COLORS) as Severity[]).map((s) => (
            <li key={s}>
              <span className="swatch" style={{ background: SEVERITY_COLORS[s] }} aria-hidden /> {s}
            </li>
          ))}
        </ul>
      </header>

      <div className="grid">
        <div className="col">
          <MediaUploader
            isStreaming={stream.isStreaming}
            onImageChange={handleImageChange}
            onSubmit={(input) => {
              setActiveBoxId(null);
              void stream.start(input);
            }}
            onCancel={stream.cancel}
          />
          <StreamingConsole
            status={stream.status}
            text={stream.text}
            transcript={stream.transcript}
            error={stream.error}
            isStreaming={stream.isStreaming}
          />
          <LatencyBar latency={stream.latency} />
        </div>

        <div className="col">
          {imageUrl ? (
            <GroundingCanvas
              key={imageUrl}
              src={imageUrl}
              alt={image?.name}
              boxes={stream.boxes}
              activeBoxId={activeBoxId}
              onActiveBoxChange={setActiveBoxId}
            />
          ) : (
            <div className="panel empty-canvas muted">Your image and its detections will appear here.</div>
          )}
        </div>
      </div>
    </main>
  );
}
