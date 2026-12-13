# AI Prompt Log — Multimodal Visual Grounding App
 
- **AI assistant used:** Claude (code generation)
- **Runtime models:** OpenAI vision model (`gpt-6.2-sol`) + OpenAI transcription (`whisper-1`)
- **Scenario:** Home Safety Inspector: upload a room photo, ask by voice or text, and get hazard boxes with severity
 
---
 
## 1. Initial Prompt
 
```text
You are a Principal Full-Stack AI Systems Architect specializing in multimodal vision-language interfaces.
 
Build a production-grade multimodal system in Python 3.11 (FastAPI) and Next.js (React 19/App Router) featuring visual grounding and real-time Server-Sent Events (SSE) streaming.
 
Use case: a Home Safety Inspector. The user uploads a photo of a room and asks a question by voice or text (e.g., "What could be dangerous for my cats here?"). The system explains hazards and marks each one with a bounding box and severity.
 
Project layout (already created):
backend/src/{main.py, schemas.py, media_processor.py, multimodal_engine.py}, backend/tests/
frontend/src/app/page.tsx, frontend/src/components/{MediaUploader.tsx, GroundingCanvas.tsx, StreamingConsole.tsx}, frontend/src/lib/sse_client.ts
 
Requirements:
 
Backend (FastAPI):
- Ingest multipart/form-data containing an image file (PNG/JPEG) and an optional audio file (WAV/MP3/WEBM) or text query string.
- If audio is provided, transcribe it using OpenAI Whisper API (client.audio.transcriptions.create).
- Image Processor (src/media_processor.py): Use Pillow to resize images exceeding 2048x2048 while preserving aspect ratio, convert to RGB, and base64-encode for VLM ingestion.
- Multimodal Engine (src/multimodal_engine.py): Call OpenAI gpt-6.2-sol requesting structured visual grounding:
  * Prompt instruction: "Detect hazards matching the query. Output markdown text explanations, and for each key entity, emit a strict tag: <box label='...' ymin='...' xmin='...' ymax='...' xmax='...' severity='LOW|MED|HIGH' /> with coordinates normalized from 0 to 1000."
- Streaming: Stream chunks via sse-starlette. Emit two event types:
  * event: text with raw token deltas for the explanation.
  * event: box parsed whenever a <box ... /> tag is completed, containing normalized coordinates.
 
Frontend (Next.js / React):
- MediaUploader: Support image drag-and-drop and browser audio recording using the MediaRecorder API.
- GroundingCanvas: Render the uploaded image responsively. Overlay an HTML5 <canvas> or absolute SVG matching the natural aspect ratio of the image.
- As box events stream in, draw labeled, color-coded bounding boxes. Adjust for responsive scaling (mapping [0, 1000] coordinates to naturalWidth vs. rendered clientWidth).
- StreamingConsole: Render streaming text analysis in real time with auto-scrolling.
 
Provide clean, modular, typed code across the designated backend and frontend files.
```
 
---
 
## 2. Raw AI Output (summary, unedited)
 
> I built the full system and sent it as multimodal-grounding.zip. It contains the FastAPI backend, the Next.js 15 / React 19 frontend, tests and a README with setup steps.
>
> What I checked: all 29 backend tests pass, and the frontend type-checks and builds for production. I also ran real backend stream output through the frontend's stream reader, cut at every possible byte position, and it read correctly every time. I didn't call the real GPT-4o or Whisper APIs because there are no API keys here. Those calls are only tested with stand-ins, so your first run with a real key is the live test.
>
> Where I changed the spec, and why:
> - Fetch instead of EventSource. The browser's EventSource can only send GET requests, so it can't upload the image file. The frontend sends a POST with fetch and reads the event stream itself (lib/sse.ts).
> - Text tokens are wrapped in JSON: event: text sends {"delta": "..."}. Sent raw, tokens that contain line breaks would be split up by the stream format and arrive changed.
> - Four extra event types besides text and box: status, transcript, error and done.
> - No Claude 3.5 Sonnet. That model has been retired. Setting VLM_PROVIDER=anthropic switches to a current Claude model. Whisper transcription always uses OpenAI.
>
> How the main parts work:
> - Box tags split across tokens: the backend holds back text only when a < could be the start of a box tag, and fixes common model mistakes (0–1 values, swapped coordinates, </box> closers, MEDIUM/CRITICAL aliases).
> - Boxes land in the right place: EXIF rotation applied server-side; coordinates mapped 0–1000 → natural pixels → displayed size, with HiDPI drawing.
> - Smooth display: tokens batched per animation frame; auto-scroll; hover highlight; recording works in Chrome/Firefox (WEBM/OGG) and Safari (MP4), and the backend detects the real audio format from file contents.
>
> One limit: GPT-4o is fine at writing explanations, but its box coordinates are often a bit off.
 
**Generated files:** `backend/src/{main.py, config.py, errors.py, schemas.py, media_processor.py, multimodal_engine.py, box_parser.py, transcriber.py}`, `backend/tests/{test_api.py, test_box_parser.py, test_media_processor.py}`, `frontend/{app/, components/, hooks/, lib/}`, `README.md`
 
**Spec deviations noticed in the draft (corrected during integration):**
- Used `pip` + `requirements.txt` and `npm` → moved into a **uv** backend and **pnpm** frontend
- No Tailwind and no `src/` folder in the frontend → files moved into `frontend/src/`, `@import "tailwindcss";` restored in `globals.css`
- 29 tests, but none match the 5 required tests, and the frontend has no tests → added `test_required.py` and the Vitest projection test
 
---
 
## 3. Audit Findings
 
### ✔ Verified correct (the 4 required audit areas)
 
| Area | Result | Evidence in the code |
|---|---|---|
| Box placement / aspect ratio | ✔ Correct | `<img>` uses `width:auto; height:auto` (no `object-fit: contain`), so there are no letterbox margins; the canvas is sized to the image's own rect via `ResizeObserver`; `mapBoxToRendered()` maps 0–1000 → natural → rendered px. Checked live: boxes stay aligned while resizing the window. |
| Tag split across chunks | ✔ Correct | `box_parser.py` keeps a growing buffer and only holds back text after a `<` that could start a tag |
| Audio format | ✔ Correct | `sniff_audio_format()` reads magic bytes (WebM = `1A 45 DF A3`); the transcriber sends `("query.webm", data, "audio/webm")` |
| Image downsampling | ✔ Correct | `exif_transpose` → RGB → `thumbnail(2048)` → JPEG → base64, run with `asyncio.to_thread` so the event loop isn't blocked |
 
---
 
### 🐞 Bug 1: Missing latency telemetry
 
- **Files:** `backend/src/main.py`, `frontend/src/lib/types.ts`, `frontend/src/lib/api.ts`, `frontend/src/hooks/useGroundingStream.ts`, `frontend/src/components/LatencyBar.tsx`, `frontend/src/app/page.tsx`
- **Problem:** The draft never measured transcription time, time to first token (TTFT) or total time, and the UI had no latency bar.
- **Why it matters:** It's a listed requirement, and without it there's no way to see where time is spent (transcription vs. model vs. streaming).
- **Fix (backend diff):**
```diff
+import time
 ...
         box_count = 0
+        t_start = time.perf_counter()
+        transcription_ms: float | None = None
+        ttft_ms: float | None = None
         try:
             ...
+                t_tx = time.perf_counter()
                 transcript = await transcriber.transcribe(audio_bytes, audio_ext)
+                transcription_ms = (time.perf_counter() - t_tx) * 1000
             ...
             yield sse("status", {"stage": "analyzing"})
+            t_vlm = time.perf_counter()
             async for event in engine.analyze(processed, effective_query):
                 ...
+                if ttft_ms is None:
+                    ttft_ms = (time.perf_counter() - t_vlm) * 1000
             ...
+            yield sse("latency", {
+                "transcription_ms": round(transcription_ms) if transcription_ms is not None else None,
+                "ttft_ms": round(ttft_ms) if ttft_ms is not None else None,
+                "total_ms": round((time.perf_counter() - t_start) * 1000),
+            })
             yield sse("done", {"boxes": box_count})
```
- **Fix (frontend):** added a `Latency` type and a `latency` stream event, stored it in the `useGroundingStream` reducer, and rendered a new `LatencyBar` component (🎙️ Transcription · ⚡ TTFT · ⏱️ Total) under the streaming console.
- **Found while fixing:** the first version forgot `import time`. Because `t_start = time.perf_counter()` runs **before** the `try:` block, the `NameError` escaped the stream's error handling and the browser only showed "Network error". Adding the import fixed it, and it showed that code outside the `try:` block isn't protected by the stream's error events.
 
---
 
### 🐞 Bug 2: Outdated OpenAI API parameters
 
- **File:** `backend/src/multimodal_engine.py` (`OpenAIVisionProvider.stream`), `backend/src/config.py`
- **Problem:** The draft defaulted to `gpt-4o` and called `chat.completions.create` with `max_tokens=...` and `temperature=0.2`. Current OpenAI models reject both.
- **Evidence 1 (live run):**
```
WARNING grounding: provider error: Error code: 400 - Unsupported parameter:
'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.
```
- **Fix 1:**
```diff
-                max_tokens=self._max_tokens,
+                max_completion_tokens=self._max_tokens,
```
- **Evidence 2 (after fix 1):**
```
WARNING grounding: provider error: Error code: 400 - Unsupported value:
'temperature' does not support 0.2 with this model. Only the default (1) value is supported.
```
- **Fix 2:**
```diff
-                temperature=0.2,
```
- **Why it matters:** Every request failed before streaming started, and the user only saw "Vision model request failed." **The draft's 29 tests all passed anyway**, because they use a mock provider and never call the real API, so mocked tests can't catch API-contract changes.
- **Trade-off:** Temperature can't be lowered for more consistent box output, so the strict tag rules in the system prompt and the parser's validation now do that job.
 
---
 
### ⚠️ Note: Prompt wording inconsistency
 
- **File:** `backend/src/multimodal_engine.py` (`GROUNDING_INSTRUCTION`)
- The instruction says "emit a strict **JSON** tag", but the required format is an XML-style `<box ... />` tag. A model following "JSON" literally would output JSON objects, and the parser would drop them. Clarifying the wording removes the ambiguity.
 
---
 
## 4. Verification
 
| Check | Result |
|---|---|
| Draft's backend tests | `uv run pytest -q` → 29 passed |
| Required tests 1–4 (backend) | `uv run pytest tests/test_required.py -v` → passed |
| Required test 5 (frontend projection) | `pnpm test` → passed |
| Live run (real OpenAI key) | 9 buttons detected on a test screenshot; boxes aligned; stay aligned while resizing; hover highlight works; latency bar shows transcription / TTFT / total |
 