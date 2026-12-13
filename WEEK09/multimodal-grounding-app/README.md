# Visual Grounding Console
 
Upload any image, ask a question by voice or text, and watch the app stream an explanation while drawing labeled boxes on the image in real time.
 
**Stack:** FastAPI (Python 3.11, uv) · Next.js App Router (TypeScript, Tailwind, pnpm) · OpenAI vision model + OpenAI transcription · Server-Sent Events
 
## Architecture
 
```mermaid
sequenceDiagram
    participant U as User (Browser)
    participant F as Next.js Frontend
    participant B as FastAPI Backend
    participant W as Whisper (Transcription)
    participant V as Vision-Language Model
 
    U->>F: Drop image + record voice / type question
    F->>B: POST /api/v1/analyze (multipart: image, audio?, query?)
    B->>B: Validate, EXIF-rotate, resize ≤2048px, RGB, base64 (in a thread)
    opt audio provided
        B->>W: audio.webm
        W-->>B: transcript
        B-->>F: event: transcript
    end
    B->>V: image + query (stream=True)
    loop each token
        V-->>B: text delta
        B-->>F: event: text
        B-->>F: event: box (when a full <box/> tag closes)
        F->>U: draw box on GroundingCanvas
    end
    B-->>F: event: latency (transcription ms, TTFT, total)
    B-->>F: event: done
```
 
## Setup
 
### Option A: Docker Compose (one command)
```bash
cp backend/.env.example backend/.env   # add your OPENAI_API_KEY
docker compose up --build              # backend :8000, frontend :3000
```
Open http://localhost:3000. The microphone works because the page runs on `localhost`.
 
### Option B: Run locally
 
**Backend (uv)**
```bash
cd backend
uv sync
cp .env.example .env      # add your OPENAI_API_KEY
uv run uvicorn src.main:app --reload --port 8000
```
 
**Frontend (pnpm)**
```bash
cd frontend
pnpm install
pnpm dev                  # http://localhost:3000
```
 
## Environment Variables (`backend/.env`)
 
| Variable | Example | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | `sk-...` | Vision model + transcription |
| `VLM_PROVIDER` | `openai` | `openai` or `anthropic` |
| `OPENAI_VLM_MODEL` | `gpt-6.2-sol` | Vision-language model ID |
| `WHISPER_MODEL` | `whisper-1` | Transcription model ID |
| `MAX_IMAGE_SIDE` | `2048` | Longest image edge before base64 |
| `CORS_ORIGINS` | `["http://localhost:3000"]` | Allowed frontend origins |
 
## Grounding Spec
 
- The model emits `<box label='...' ymin='...' xmin='...' ymax='...' xmax='...' severity='LOW|MED|HIGH' />`
- Coordinates are **`[ymin, xmin, ymax, xmax]`**, normalized **0–1000** to the full image (y first)
- The backend parses tags from a **growing buffer**, so a tag split across tokens is still read correctly
- The frontend maps 0–1000 → natural pixels → displayed pixels, and redraws on every resize (`ResizeObserver`)
- Severity colors: HIGH red · MED orange · LOW green
 
### SSE events
| Event | Payload |
|---|---|
| `status` | `{"stage": "transcribing" \| "analyzing"}` |
| `transcript` | `{"text": "..."}` |
| `text` | `{"delta": "..."}` |
| `box` | `{"id", "label", "ymin", "xmin", "ymax", "xmax", "severity"}` |
| `latency` | `{"transcription_ms", "ttft_ms", "total_ms"}` |
| `error` | `{"message", "retryable"}` |
| `done` | `{"boxes": n}` |
 
## Commands
 
| Task | Command |
|---|---|
| Run everything | `docker compose up --build` |
| Stop | `docker compose down` |
| Backend dev server | `cd backend && uv run uvicorn src.main:app --reload --port 8000` |
| Frontend dev server | `cd frontend && pnpm dev` |
| Backend tests (1–4) | `cd backend && uv run pytest tests/test_required.py -v` |
| All backend tests | `cd backend && uv run pytest -v` |
| Frontend test (5) | `cd frontend && pnpm test` |
 
## Tests
 
| # | Test | Checks |
|---|---|---|
| 1 | Image pipeline | 4000×3000 → long edge 2048, RGB, EXIF orientation kept |
| 2 | WebM audio | WebM bytes sent as a valid `.webm` file payload |
| 3 | SSE protocol | `text/event-stream` with `event: text` + `event: box`; a tag split across chunks is reassembled |
| 4 | Coordinate range | Every coordinate within 0–1000 |
| 5 | Projection | `[100,200,500,600]` on 1000×1000 shown at 500×500 → `[50,100,250,300]` |
 
## AI Audit Summary
 
Full details in [`ai_prompt_log.md`](./ai_prompt_log.md).
 
| # | Finding | Fix |
|---|---|---|
| 1 | No latency telemetry (transcription ms, TTFT, total) | Timed each stage with `time.perf_counter()`, added `event: latency` + `LatencyBar` |
| 2 | Outdated model API params: `max_tokens` and `temperature=0.2` rejected by the current OpenAI model (400 errors) | Switched to `max_completion_tokens`, removed `temperature` |
| ✔ | Box placement, chunk-split tags, WebM audio, image downsampling | Audited and verified correct in the draft |
 
The draft's 29 tests all passed even with bug 2, because they use a mock provider and never call the real API.
 
## Known Limits
- GPT models can place boxes slightly loosely compared with grounding-specialized models.
- Temperature can't be lowered on the current model, so output consistency relies on strict tag rules in the system prompt and parser validation.
 