# AI Prompt Log: 3-Agent Dev Squad

## Tool & model
- Draft generated with **Claude Code** (one prompt, output committed unedited as `W8 dev squad: raw AI draft (unedited)`).
- Agents call **OpenAI gpt-4o-mini** with strict JSON-schema structured outputs.

## Prompt used
```text
You are a Principal AI Agent Architect specializing in autonomous multi-agent software engineering systems.

Build a production-ready, 3-agent software development squad in Python 3.11+ that iteratively writes, tests, and refines code until test suites pass.

The project is already initialized with uv and the folder layout exists (empty files). Fill in the existing files only. Do not add new dependencies. Use the OpenAI API (model: gpt-4o-mini) via OPENAI_API_KEY from .env.

Architecture & Requirements:
- Schemas (src/schemas.py): SpecArtifact, CodeArtifact, QAReport (status PASSED / NEEDS_REVISION / MAX_CYCLES_EXCEEDED).
- 3 agents (src/agents/): Spec Agent -> SpecArtifact; Coder Agent (spec + optional previous QAReport) -> CodeArtifact; Reviewer/QA Agent runs tests via the sandbox -> QAReport.
- Sandbox (src/sandbox.py): isolated subprocess.run(), 10 s timeout, tempfile.TemporaryDirectory, capture stdout/stderr/exit code.
- Orchestrator (src/orchestrator.py): Spec -> Coder -> QA -> [FAIL -> Coder with QA feedback]; max_iterations = 4 then MAX_CYCLES_EXCEEDED + failure trace; agents exchange Pydantic summaries, not raw histories.

Provide clean, modular, typed code split across the designated files. Do not write the UI (app.py) or the tests yet.
```
(Adapted from the course sample prompt: added the "use the existing uv setup" and "no UI/tests yet" lines.)

## Audit: required checks
| Area | Finding | Evidence |
|---|---|---|
| Arbitrary code execution | PASS: list args, no `shell=True`, `timeout=10`, temp dir, scrubbed env (no API key). **FAIL in static gate: see Flaw 2** | `sandbox.py` `run_tests`; `reviewer_agent.py` `static_check` |
| Context bloat | PASS: Coder gets spec + latest CodeArtifact + latest QAReport only; feedback and output are capped | `coder_agent.py` `_build_prompt`; `orchestrator.py` loop |
| Sycophancy | PASS: `tests_passed` comes from the sandbox exit code, not the LLM. **FAIL: skipped tests count as a pass, see Flaw 1** | `sandbox.py` `SandboxResult.success` |
| Infinite loop | PASS: `for iteration in range(1, max_iterations + 1)`; ends with `MAX_CYCLES_EXCEEDED` + logged trace | `orchestrator.py` |

## Flaw 1: skipped / xfail tests count as PASSED
- **What:** `success = exit_code == 0 and passed > 0`. pytest exits 0 when tests are skipped or xfail. The summary regex already matched `skipped`, but `_parse_counts` discarded it.
- **Why it matters:** a Coder revision could mark the failing test `@pytest.mark.skip` and the squad would report convergence. The "exit code, not the LLM" rule is bypassed by the Coder instead of the reviewer.
- **Before:** `[Flaw 1] skip loophole -> exit=0 success=True status=PASSED`
- **Fix:**
```diff
# src/sandbox.py
      errors: int
+     skipped: int = 0  # skipped + xfailed + xpassed

-     return self.exit_code == 0 and not self.timed_out and self.passed > 0
+     return (
+         self.exit_code == 0
+         and not self.timed_out
+         and self.passed > 0
+         and self.skipped == 0
+     )

-     elif kind.startswith("error"):
-         errors = n
-     return passed, failed, errors
+     elif kind.startswith("error"):
+         errors = n
+     else:  # skipped / xfailed / xpassed
+         skipped += n
+     return passed, failed, errors, skipped

# src/agents/reviewer_agent.py
+ # Deterministic gate: skip/xfail can't be used to dodge a failing test.
+ if result.exit_code == 0 and result.skipped:
+     return QAReport(tests_passed=False, ..., status="NEEDS_REVISION")
```
- **After:** `[Flaw 1] skip loophole -> exit=0 success=False status=NEEDS_REVISION`

## Flaw 2: static "forbidden import" check is easy to bypass
- **What:** the reviewer blocked `subprocess`, `socket`, `eval`, but not `os`, `importlib` or `builtins`. Generated tests could run shell commands with `os.popen()` / `os.system()` and still pass the static check.
- **Why it matters:** the denylist looked like an arbitrary-code-execution guard but left the most common route open.
- **Before:** `[Flaw 2] static_check issues=[] -> status=PASSED` (the test ran `echo SHELL_RAN` through a shell)
- **Fix:**
```diff
# src/agents/reviewer_agent.py
  _SUSPICIOUS_MODULES = frozenset({
      "subprocess", "socket", "shutil", "ctypes", "multiprocessing", "requests", "urllib",
+     "os", "importlib", "builtins", "pty", "signal",
  })
- _SUSPICIOUS_CALLS = frozenset({"eval", "exec", "__import__", "compile"})
+ _SUSPICIOUS_CALLS = frozenset({"eval", "exec", "__import__", "compile", "open", "breakpoint"})
```
- **After:** `[Flaw 2] static_check issues=["test_solution.py line 1: forbidden import 'os'."] -> status=NEEDS_REVISION`
- Proof script: `scripts/audit_probe.py` (no API calls). Fix script: `scripts/apply_audit_fix.py`.

## Known limitations (not fixed)
- **Denylist is defense in depth, not a boundary:** obfuscated access (e.g. through `__builtins__` lookups) can still get around a static check. The real boundary would be a container (Docker / gVisor).
- **Timeout kills only the pytest process:** `subprocess.run(timeout=...)` does not kill child processes the code might start. A process group kill or a container would cover that.
- **`preexec_fn` and threads:** Python's docs warn `preexec_fn` is not thread-safe, and Streamlit runs scripts in a thread.
- **Spec coverage not enforced:** the Coder is told to write one test per spec case, but nothing checks it.

## Live-run findings (real API)
- **Wrong test oracle (gpt-4o-mini):** the Spec/Coder computed wrong expected values (e.g. `MMMCMXC` expected 3900/1990; correct is 3990), and the LLM reviewer agreed with the wrong test 3 of 4 times. The exit-code rule never allowed a false PASS; the hard stop ended the loop at 4. Evidence: `demo_logs/`.
- **Invented requirements (gpt-4o-mini):** the Spec Agent added limits the request did not ask for (e.g. "IIIIIIIIII must raise ValueError" when the request said "no upper limit"), so the squad could not converge.
- **Fixes applied:** the Spec prompt now treats expected values as the test oracle (compute step by step, prefer short inputs); the sandbox disables the pytest-asyncio plugin so its warning no longer pollutes QA feedback. Further prompt rules made results worse and were reverted.
- **Result:** with **gpt-5.1** (sidebar Model box), Run A converged at 1/4 and Run B (bug injection) failed on #1 and self-healed on #2. gpt-4o-mini stays the default to keep costs low.
