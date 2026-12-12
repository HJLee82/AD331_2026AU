# AI Prompt Log

## 1. Initial Prompt

You are a Principal Full-Stack AI Systems Architect specializing in multimodal vision-language interfaces.

Build a production-grade multimodal system in Python 3.11 (FastAPI) and Next.js (React 19/App Router) featuring visual grounding and real-time Server-Sent Events (SSE) streaming.

 

Requirements:

Backend (FastAPI):
   - Ingest `multipart/form-data` containing an image file (PNG/JPEG) and an optional audio file (WAV/MP3/WEBM) or text query string.

   - If audio is provided, transcribe it using OpenAI Whisper API (`client.audio.transcriptions.create`).

   - Image Processor (src/media_processor.py): Use Pillow to resize images exceeding 2048x2048 while preserving aspect ratio, convert to RGB, and base64-encode for VLM ingestion.

   - Multimodal Engine (src/multimodal_engine.py): Call GPT-4o (or Claude 3.5 Sonnet) requesting structured visual grounding:

     * Prompt instruction: "Detect objects matching the query. Output markdown text explanations, and for each key entity, emit a strict JSON tag: <box label='...' ymin='...' xmin='...' ymax='...' xmax='...' severity='LOW|MED|HIGH' /> with coordinates normalized from 0 to 1000."

   - Streaming: Stream chunks via `sse-starlette` (EventSource format). Emit two event types:

     * `event: text` with raw token deltas for the explanation.

     * `event: box` parsed whenever a `<box ... />` tag is completed, containing normalized coordinates.

 

Frontend (Next.js 14/15 / React):
   - MediaUploader: Support image drag-and-drop and browser audio recording using the MediaRecorder API.

   - GroundingCanvas: Render the uploaded image responsively. Overlay an HTML5 `<canvas>` or absolute SVG matching the natural aspect ratio of the image.

   - As `box` events stream in via SSE, draw labeled, color-coded bounding boxes on the canvas. Adjust for responsive scaling (mapping [0, 1000] coordinates to naturalWidth vs. rendered clientWidth).

   - StreamingConsole: Render streaming text analysis in real time with auto-scrolling.

 

Provide clean, modular, typed code across the designated backend and frontend files.


## 2. Raw AI Output
(paste Claude's original output, untouched)

## 3. Audit Findings

### Bug 1: <short title>
- **File:** `frontend/src/components/GroundingCanvas.tsx`
- **Problem:** what's wrong
- **Why it matters:** what breaks for the user
- **Fix (diff):**
  ```diff
  - old line
  + new line
  ```

### Bug 2: ...