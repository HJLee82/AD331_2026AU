"use client";

import { useCallback, useEffect, useReducer, useRef } from "react";

import { streamAnalysis } from "@/lib/api";
import type { AnalyzeInput, BoundingBox, Latency, StreamStatus } from "@/lib/types";

interface State {
  status: StreamStatus;
  text: string;
  boxes: BoundingBox[];
  transcript: string | null;
  error: string | null;
  latency: Latency | null; 
}

type Action =
  | { type: "start" }
  | { type: "stage"; stage: "transcribing" | "analyzing" }
  | { type: "text"; chunk: string }
  | { type: "box"; box: BoundingBox }
  | { type: "transcript"; text: string }
  | { type: "error"; message: string }
  | { type: "done" }
  | { type: "eof" }
  | { type: "cancelled" }
  | { type: "reset" }
  | { type: "latency"; latency: Latency };

const initialState: State = { status: "idle", text: "", boxes: [], transcript: null, error: null, latency: null };

const ACTIVE: ReadonlySet<StreamStatus> = new Set(["uploading", "transcribing", "analyzing"]);

function reducer(state: State, action: Action): State {
  switch (action.type) {
    case "start":
      return { ...initialState, status: "uploading" };
    case "stage":
      return { ...state, status: action.stage };
    case "text":
      return { ...state, text: state.text + action.chunk };
    case "box":
      return state.boxes.some((b) => b.id === action.box.id)
        ? state
        : { ...state, boxes: [...state.boxes, action.box] };
    case "transcript":
      return { ...state, transcript: action.text };
    case "latency":
      return { ...state, latency: action.latency };
    case "error":
      return { ...state, status: "error", error: action.message };
    case "done":
      return { ...state, status: "done" };
    case "eof":
      // Server closed without `done`/`error` (proxy timeout, crash, network drop).
      return ACTIVE.has(state.status)
        ? { ...state, status: "error", error: "Connection closed before the analysis finished." }
        : state;
    case "cancelled":
      return ACTIVE.has(state.status) ? { ...state, status: "cancelled" } : state;
    case "reset":
      return initialState;
  }
}

export function useGroundingStream() {
  const [state, dispatch] = useReducer(reducer, initialState);
  const abortRef = useRef<AbortController | null>(null);

  // Token deltas arrive far faster than 60fps; coalesce them per animation frame
  // so the markdown console re-renders at most once per frame.
  const pendingText = useRef("");
  const rafId = useRef<number | null>(null);

  const flushText = useCallback(() => {
    if (rafId.current !== null) {
      cancelAnimationFrame(rafId.current);
      rafId.current = null;
    }
    if (pendingText.current) {
      dispatch({ type: "text", chunk: pendingText.current });
      pendingText.current = "";
    }
  }, []);

  const queueText = useCallback(
    (delta: string) => {
      pendingText.current += delta;
      if (rafId.current === null) {
        rafId.current = requestAnimationFrame(() => {
          rafId.current = null;
          flushText();
        });
      }
    },
    [flushText],
  );

  const start = useCallback(
    async (input: AnalyzeInput) => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      pendingText.current = "";
      flushText();
      dispatch({ type: "start" });

      try {
        for await (const ev of streamAnalysis(input, controller.signal)) {
          if (controller.signal.aborted) return;
          switch (ev.type) {
            case "text":
              queueText(ev.delta);
              break;
            case "box":
              dispatch({ type: "box", box: ev.box });
              break;
            case "transcript":
              dispatch({ type: "transcript", text: ev.text });
              break;
            case "status":
              dispatch({ type: "stage", stage: ev.stage });
              break;
            case "latency":
              dispatch({ type: "latency", latency: ev.latency });
              break;
            case "error":
              flushText();
              dispatch({ type: "error", message: ev.message });
              break;
            case "done":
              flushText();
              dispatch({ type: "done" });
              break;
          }
        }
        flushText();
        dispatch({ type: "eof" });
      } catch (err) {
        if (controller.signal.aborted) return;
        flushText();
        dispatch({ type: "error", message: err instanceof Error ? err.message : "Network error" });
      } finally {
        if (abortRef.current === controller) abortRef.current = null;
      }
    },
    [flushText, queueText],
  );

  const cancel = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    flushText();
    dispatch({ type: "cancelled" });
  }, [flushText]);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    pendingText.current = "";
    flushText();
    dispatch({ type: "reset" });
  }, [flushText]);

  useEffect(
    () => () => {
      abortRef.current?.abort();
      if (rafId.current !== null) cancelAnimationFrame(rafId.current);
    },
    [],
  );

  return { ...state, isStreaming: ACTIVE.has(state.status), start, cancel, reset };
}
