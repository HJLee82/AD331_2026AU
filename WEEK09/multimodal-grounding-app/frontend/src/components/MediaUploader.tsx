"use client";

import { useId, useRef, useState, type DragEvent, type FormEvent } from "react";

import { useAudioRecorder } from "@/hooks/useAudioRecorder";
import { useObjectUrl } from "@/hooks/useObjectUrl";
import type { AnalyzeInput } from "@/lib/types";

const IMAGE_TYPES = ["image/png", "image/jpeg"];
const AUDIO_ACCEPT = "audio/wav,audio/x-wav,audio/mpeg,audio/webm,.wav,.mp3,.webm";
const MAX_IMAGE_BYTES = 20 * 1024 * 1024;
const MAX_AUDIO_BYTES = 25 * 1024 * 1024;

interface MediaUploaderProps {
  isStreaming: boolean;
  onImageChange: (file: File | null) => void;
  onSubmit: (input: AnalyzeInput) => void;
  onCancel: () => void;
}

const fmtTime = (ms: number) => {
  const s = Math.floor(ms / 1000);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};

export function MediaUploader({ isStreaming, onImageChange, onSubmit, onCancel }: MediaUploaderProps) {
  const ids = { query: useId(), audio: useId() };
  const imageInput = useRef<HTMLInputElement>(null);
  const audioInput = useRef<HTMLInputElement>(null);

  const [image, setImage] = useState<File | null>(null);
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [query, setQuery] = useState("");
  const [dragging, setDragging] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);

  const recorder = useAudioRecorder();
  const audio: Blob | null = audioFile ?? recorder.blob;
  const audioUrl = useObjectUrl(audio);

  const acceptImage = (file: File | undefined) => {
    if (!file) return;
    if (!IMAGE_TYPES.includes(file.type)) return setFileError("Only PNG and JPEG images are supported.");
    if (file.size > MAX_IMAGE_BYTES) return setFileError("Image must be 20 MB or smaller.");
    setFileError(null);
    setImage(file);
    onImageChange(file);
  };

  const acceptAudio = (file: File | undefined) => {
    if (!file) return;
    if (file.size > MAX_AUDIO_BYTES) return setFileError("Audio must be 25 MB or smaller.");
    setFileError(null);
    recorder.clear();
    setAudioFile(file);
  };

  const clearAudio = () => {
    setAudioFile(null);
    recorder.clear();
    if (audioInput.current) audioInput.current.value = "";
  };

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    if (!isStreaming) acceptImage(e.dataTransfer.files[0]);
  };

  const canSubmit = !!image && (query.trim().length > 0 || !!audio) && recorder.state !== "recording";

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!image || !canSubmit || isStreaming) return;
    onSubmit({ image, audio, query });
  };

  return (
    <form className="panel uploader" onSubmit={submit}>
      <div
        className={`dropzone${dragging ? " is-dragging" : ""}${image ? " has-file" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          e.dataTransfer.dropEffect = "copy";
        }}
        onDragEnter={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false);
        }}
        onDrop={onDrop}
      >
        <p className="dropzone-title">{image ? image.name : "Drop a PNG or JPEG here"}</p>
        <button type="button" className="btn btn-ghost" disabled={isStreaming} onClick={() => imageInput.current?.click()}>
          {image ? "Replace image" : "Browse files"}
        </button>
        <input
          ref={imageInput}
          type="file"
          accept={IMAGE_TYPES.join(",")}
          hidden
          onChange={(e) => {
            acceptImage(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </div>

      <label className="field-label" htmlFor={ids.query}>
        Text query
      </label>
      <textarea
        id={ids.query}
        className="textarea"
        rows={3}
        maxLength={2000}
        placeholder="e.g. Find structural damage and rate its severity"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        disabled={isStreaming}
      />

      <fieldset className="audio-row" disabled={isStreaming}>
        <legend className="field-label">Voice query (optional)</legend>
        {recorder.supported ? (
          recorder.state === "recording" ? (
            <button type="button" className="btn btn-danger" onClick={recorder.stop}>
              <span className="rec-dot" aria-hidden /> Stop · {fmtTime(recorder.elapsedMs)}
            </button>
          ) : (
            <button
              type="button"
              className="btn"
              onClick={() => {
                setAudioFile(null);
                void recorder.start();
              }}
              disabled={recorder.state === "requesting"}
            >
              {recorder.state === "requesting" ? "Waiting for mic…" : "🎙 Record"}
            </button>
          )
        ) : (
          <span className="muted">Recording isn’t supported in this browser.</span>
        )}
        <button type="button" className="btn btn-ghost" onClick={() => audioInput.current?.click()}>
          Upload audio
        </button>
        <input
          id={ids.audio}
          ref={audioInput}
          type="file"
          accept={AUDIO_ACCEPT}
          hidden
          onChange={(e) => acceptAudio(e.target.files?.[0])}
        />
        {audioUrl && (
          <div className="audio-preview">
            <audio controls src={audioUrl} />
            <button type="button" className="btn btn-ghost btn-sm" onClick={clearAudio}>
              Remove
            </button>
          </div>
        )}
      </fieldset>

      {(fileError || recorder.error) && (
        <p className="error-text" role="alert">
          {fileError ?? recorder.error}
        </p>
      )}

      <div className="actions">
        {isStreaming ? (
          <button type="button" className="btn btn-danger" onClick={onCancel}>
            Cancel
          </button>
        ) : (
          <button type="submit" className="btn btn-primary" disabled={!canSubmit}>
            Analyze
          </button>
        )}
      </div>
    </form>
  );
}
