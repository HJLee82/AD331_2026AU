# 3-Agent Dev Squad: Iterative QA Convergence

A Spec → Coder → QA squad that writes Python code and a pytest suite, runs the tests in a sandboxed subprocess, and loops back to the Coder with QA feedback until every test passes or 4 cycles are used.

- **Orchestration:** custom Python state loop (`src/orchestrator.py`)
- **Models:** OpenAI, strict JSON-schema structured outputs. Default `gpt-4o-mini`; the demo uses `gpt-5.1` (sidebar **Model** box).
- **UI:** Streamlit (`src/app.py`): Spec Board, Coder Terminal, QA Console, Timeline, iteration badge, convergence status, bug-injection toggle.

## System architecture

```mermaid
flowchart LR
    U[User request] --> S["Spec Agent<br/>→ SpecArtifact"]
    S --> C["Coder Agent<br/>→ CodeArtifact"]
    C --> R["Sandbox runner<br/>pytest in isolated subprocess"]
    R --> Q["QA Agent<br/>→ QAReport"]
    Q --> G{"Review gate<br/>exit code 0 · ≥1 passed<br/>no skip/xfail"}
    G -- pass --> F["PASSED<br/>final solution.py + tests"]
    G -- "fail, iteration < 4" --> D["Diagnostic feedback<br/>latest QAReport only"]
    D --> C
    G -- "fail, iteration = 4" --> X["MAX_CYCLES_EXCEEDED<br/>failure trace logged"]
```

The QA Agent runs static checks (syntax, forbidden imports/calls, test wiring) **before** the sandbox, so broken or unsafe code is never executed.

## Installation & setup (uv, Python 3.11+)

```bash
git clone https://github.com/HJLee82/AD331_2026AU.git
cd AD331_2026AU/WEEK08/multi-agent-dev-squad
uv sync
cp .env.example .env        # then set OPENAI_API_KEY in .env
```

## Execution commands

| Task | Command |
|---|---|
| Web UI | `uv run streamlit run src/app.py` → http://localhost:8501 |
| Command line | `uv run python -m src.orchestrator "<feature request>"` |
| Test harness | `uv run pytest -v` |
| Docker UI | `docker compose up --build` → http://localhost:8501 |
| Docker tests | `docker compose run --rm tests` |
| Audit proof (no API) | `PYTHONPATH=. uv run python scripts/audit_probe.py` |

## Agents & schemas

| Agent | Input | Output | Role |
|---|---|---|---|
| Spec Agent | user request | `SpecArtifact` | requirements, concrete test cases, exact interfaces |
| Coder Agent | spec + **latest** code + **latest** QA report | `CodeArtifact` | writes `solution.py` and `test_solution.py` |
| QA Agent | `CodeArtifact` (+ spec) | `QAReport` | static checks → sandbox run → pass/fail from exit code; LLM only writes fix instructions |

| Schema | Fields |
|---|---|
| `SpecArtifact` | `feature_name: str`, `requirements: list[str]`, `test_cases: list[str]`, `interfaces: str` |
| `CodeArtifact` | `implementation_code: str`, `test_code: str`, `iteration: int (≥ 1)` |
| `QAReport` | `tests_passed: bool`, `total_tests: int`, `failed_tests: int`, `execution_output: str`, `review_feedback: list[str]`, `status: PASSED \| NEEDS_REVISION \| MAX_CYCLES_EXCEEDED` |

All schemas use `extra="forbid"` and are sent to the model as strict JSON schemas.

**Least-privilege context passing.** Agents never share a chat history. Each call is stateless: one structured request in, one Pydantic object out. On a revision the Coder receives only the spec, its latest `CodeArtifact` and the latest `QAReport` (feedback capped at 10 items, test output capped at 3,000 chars), so the prompt size stays flat across iterations. The orchestrator keeps a compact per-iteration trace for logging only; it is never sent to a model.

## Sandbox security boundaries

| Control | How |
|---|---|
| No shell | `subprocess.run([...])` with a list of args, never `shell=True` |
| Timeout | 10 s wall-clock (`TimeoutExpired` caught → `timed_out=True`, process killed) + CPU rlimit |
| Isolation | fresh `tempfile.TemporaryDirectory` per run, used as `cwd` and `HOME` |
| No secrets | scrubbed environment: `OPENAI_API_KEY` and other variables are not passed in |
| Resource limits | POSIX rlimits: CPU time, 10 MB file size, 1 GB memory (Linux) |
| Static gate | blocks `os`, `subprocess`, `socket`, `shutil`, `ctypes`, `importlib`, `builtins`, … and `eval`, `exec`, `__import__`, `open` before anything runs |
| Deterministic verdict | `tests_passed` comes from pytest's exit code (0, ≥ 1 passed, no skipped/xfail), never from the LLM |

**Limits:** this is process-level isolation, not a container boundary. A subprocess can still reach the network, and a static denylist can be bypassed by obfuscation. For untrusted workloads, run inside Docker (provided) or gVisor/Firecracker. `preexec_fn` is not thread-safe per the Python docs, and Streamlit runs scripts in a thread.

## Tests (6, all passing, no API calls)

| File | Tests |
|---|---|
| `tests/test_sandbox.py` | passing run → exit 0 + `tests_passed`; `assert 1 == 2` → non-zero exit + trace captured; `while True` → killed at the 10 s limit |
| `tests/test_schemas.py` | all 3 artifacts round-trip through JSON; missing field, wrong type, extra field, `iteration=0`, bad status, negative count are rejected |
| `tests/test_orchestration.py` | pass on iteration 1 → stops immediately; constant failure → stops at exactly 4 with `MAX_CYCLES_EXCEEDED`; each revision receives only the latest QA report |

## AI audit log summary

Full details, prompt and diffs: [`ai_prompt_log.md`](ai_prompt_log.md).

- **Initial generation:** one prompt in Claude Code, committed unedited as the raw draft.
- **Passed audit checks:** no `shell=True`, bounded context, exit-code verdict, hard stop at 4.
- **Flaw 1: skipped/xfail tests counted as PASSED.** pytest exits 0 for skipped tests, so a Coder could skip a failing test. Fixed: skipped tests are counted, and any skip/xfail → `NEEDS_REVISION`.
- **Flaw 2: static check bypass.** `os`, `importlib` and `builtins` weren't blocked, so `os.popen()` could run shell commands. Fixed: denylist extended (+ `open`, `breakpoint`).
- **Live-run findings:** with `gpt-4o-mini`, the Spec Agent sometimes computed wrong expected values or invented rules the request didn't ask for; the exit-code rule never allowed a false PASS, and the hard stop ended every non-converging loop (`demo_logs/`). The Spec prompt now treats expected values as a test oracle. With `gpt-5.1`, a normal run converged at 1/4 and a bug-injection run self-healed at 2/4.

## Bug-injection demo

The sidebar toggle adds a known bug after the Coder's first attempt (numeric results +1, booleans flipped). Iteration 1 fails, the QA Agent sends the exact failure trace to the Coder, and iteration 2 removes the bug and goes green.
