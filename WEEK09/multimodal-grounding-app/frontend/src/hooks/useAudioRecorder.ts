"use client";

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";

// Chrome/Firefox → webm/ogg (opus); Safari → mp4 (aac). Backend sniffs all of them.
const MIME_CANDIDATES = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];

export type RecorderState = "idle" | "requesting" | "recording";

const noopSubscribe = () => () => undefined;
const isSupported = () =>
  typeof window !== "undefined" &&
  typeof window.MediaRecorder !== "undefined" &&
  !!navigator.mediaDevices?.getUserMedia;

function describeMediaError(err: unknown): string {
  if (err instanceof DOMException) {
    if (err.name === "NotAllowedError") return "Microphone permission was denied.";
    if (err.name === "NotFoundError") return "No microphone was found.";
    if (err.name === "NotReadableError") return "The microphone is in use by another app.";
  }
  return "Could not start recording.";
}

export function useAudioRecorder({ maxDurationMs = 120_000 }: { maxDurationMs?: number } = {}) {
  // SSR-safe feature detection without a hydration mismatch.
  const supported = useSyncExternalStore(noopSubscribe, isSupported, () => false);

  const [state, setState] = useState<RecorderState>("idle");
  const [blob, setBlob] = useState<Blob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [elapsedMs, setElapsedMs] = useState(0);

  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const releaseResources = useCallback(() => {
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    recorderRef.current = null;
  }, []);

  const stop = useCallback(() => {
    const rec = recorderRef.current;
    if (rec && rec.state !== "inactive") rec.stop(); // onstop assembles the blob
  }, []);

  const start = useCallback(async () => {
    if (!supported || recorderRef.current) return;
    setError(null);
    setState("requesting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true },
      });
      streamRef.current = stream;

      const mimeType = MIME_CANDIDATES.find((t) => MediaRecorder.isTypeSupported(t));
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      chunksRef.current = [];

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      recorder.onstop = () => {
        const out = new Blob(chunksRef.current, { type: recorder.mimeType || mimeType || "audio/webm" });
        chunksRef.current = [];
        if (out.size > 0) setBlob(out);
        releaseResources();
        setState("idle");
      };
      recorder.onerror = () => {
        setError("Recording failed.");
        stop();
      };

      recorderRef.current = recorder;
      recorder.start(250); // timeslice so data isn't lost if the tab is closed mid-record
      setBlob(null);
      setElapsedMs(0);
      const startedAt = performance.now();
      timerRef.current = setInterval(() => {
        const ms = performance.now() - startedAt;
        setElapsedMs(ms);
        if (ms >= maxDurationMs) stop();
      }, 200);
      setState("recording");
    } catch (err) {
      releaseResources();
      setState("idle");
      setError(describeMediaError(err));
    }
  }, [supported, maxDurationMs, releaseResources, stop]);

  const clear = useCallback(() => {
    setBlob(null);
    setElapsedMs(0);
  }, []);

  useEffect(
    () => () => {
      const rec = recorderRef.current;
      if (rec && rec.state !== "inactive") {
        rec.onstop = null;
        rec.stop();
      }
      releaseResources();
    },
    [releaseResources],
  );

  return { supported, state, blob, error, elapsedMs, start, stop, clear };
}
