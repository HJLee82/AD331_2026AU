"use client";

import { useLayoutEffect, useRef } from "react";
import ReactMarkdown from "react-markdown";

import type { StreamStatus } from "@/lib/types";

const STATUS_LABEL: Record<StreamStatus, string> = {
  idle: "Ready",
  uploading: "Uploading…",
  transcribing: "Transcribing audio…",
  analyzing: "Analyzing image…",
  done: "Complete",
  cancelled: "Cancelled",
  error: "Error",
};

const STICK_THRESHOLD_PX = 32;

interface StreamingConsoleProps {
  status: StreamStatus;
  text: string;
  transcript: string | null;
  error: string | null;
  isStreaming: boolean;
}

export function StreamingConsole({ status, text, transcript, error, isStreaming }: StreamingConsoleProps) {
  const bodyRef = useRef<HTMLDivElement>(null);
  // Auto-scroll only while the user is pinned to the bottom; scrolling up pauses it.
  const stickToBottom = useRef(true);

  const onScroll = () => {
    const el = bodyRef.current;
    if (!el) return;
    stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < STICK_THRESHOLD_PX;
  };

  useLayoutEffect(() => {
    const el = bodyRef.current;
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight;
  }, [text, transcript, error]);

  useLayoutEffect(() => {
    if (status === "uploading") stickToBottom.current = true; // new run → re-pin
  }, [status]);

  return (
    <section className="panel console" aria-label="Analysis output">
      <header className="console-header">
        <span className={`status-dot status-${status}`} aria-hidden />
        <span>{STATUS_LABEL[status]}</span>
      </header>

      <div
        ref={bodyRef}
        className="console-body"
        onScroll={onScroll}
        role="log"
        aria-live="polite"
        aria-busy={isStreaming}
      >
        {transcript !== null && (
          <blockquote className="transcript">
            <strong>Heard:</strong> {transcript || <em>(no speech detected)</em>}
          </blockquote>
        )}

        {text ? (
          <div className="markdown">
            <ReactMarkdown>{text}</ReactMarkdown>
            {isStreaming && <span className="caret" aria-hidden />}
          </div>
        ) : (
          status === "idle" && <p className="muted">Upload an image and ask a question to begin.</p>
        )}

        {error && (
          <p className="error-text" role="alert">
            {error}
          </p>
        )}
      </div>
    </section>
  );
}
