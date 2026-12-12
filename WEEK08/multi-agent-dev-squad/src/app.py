"""Streamlit UI for the 3-agent dev squad.

Run from the project root:  uv run streamlit run src/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # import src.* as a package (the agents use relative imports)
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.agents import DEFAULT_MODEL
from src.orchestrator import MAX_ITERATIONS, OrchestrationResult, Orchestrator
from src.schemas import CodeArtifact, QAReport, SpecArtifact

STATUS = {
    "running": "🟡 IN PROGRESS",
    "NEEDS_REVISION": "🟡 IN PROGRESS",
    "PASSED": "🟢 CONVERGED (ALL TESTS PASS)",
    "MAX_CYCLES_EXCEEDED": "🔴 TERMINATED (MAX CYCLES)",
}

SAMPLES = {
    "Roman numerals": (
        "roman_to_int(s: str) -> int. Values: I=1, V=5, X=10, L=50, C=100, D=500, M=1000. "
        "Read s left to right: if a numeral is smaller than the numeral right after it, subtract it; "
        "otherwise add it. There is no upper limit and no canonical-form check "
        "(IIII == 4, VV == 10, MMMM == 4000, MCMXCIV == 1994). "
        "Raise ValueError only if s is empty or contains a character other than I, V, X, L, C, D, M."
    ),
    "Token Bucket rate limiter": (
        "TokenBucket(capacity: int, refill_rate: float, clock: Callable[[], float]). "
        "The bucket starts full: tokens == capacity (a float attribute). "
        "Before every consume, refill: tokens = min(capacity, tokens + (clock() - last_time) * refill_rate), "
        "then last_time = clock(). consume(n: int) -> bool: if tokens >= n, subtract n and return True; "
        "otherwise return False and change nothing. Raise ValueError if capacity <= 0, refill_rate <= 0, "
        "n <= 0, or n > capacity. Tests must use a fake clock that the test advances manually, never time.sleep."
    ),
    "LRU cache with TTL": (
        "LRUCache(max_size: int, ttl_seconds: float, clock: Callable[[], float]). put(key, value) stores the "
        "value with timestamp clock(); an existing key is updated and becomes most recently used; if size "
        "would exceed max_size, evict the least recently used key. get(key) returns the value and marks it "
        "most recently used, or returns None if the key is missing or clock() - timestamp >= ttl_seconds "
        "(expired keys are deleted). Raise ValueError if max_size <= 0 or ttl_seconds <= 0. "
        "Tests must use a fake clock that the test advances manually, never time.sleep."
    ),
}

# Demo-only bug: wraps every public function/method in solution.py so its result is wrong
# (numbers +1, booleans flipped, strings + "!"). Exceptions still raise normally.
BUG_BLOCK = """
# --- injected bug (demo: Adversarial Bug Injection) ---
import functools as _ft

def _sabotage(fn):
    @_ft.wraps(fn)
    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        if isinstance(result, bool):
            return not result
        if isinstance(result, (int, float)):
            return result + 1
        if isinstance(result, str):
            return result + "!"
        return result
    return wrapper

for _name, _obj in list(globals().items()):
    if _name.startswith("_") or getattr(_obj, "__module__", None) != __name__:
        continue
    if isinstance(_obj, type):
        for _m, _f in list(vars(_obj).items()):
            if not _m.startswith("_") and callable(_f) and not isinstance(_f, (staticmethod, classmethod)):
                setattr(_obj, _m, _sabotage(_f))
    elif callable(_obj):
        globals()[_name] = _sabotage(_obj)
"""


class BugInjectingCoder:
    """Wraps the real Coder Agent. On iteration 1 it plants BUG_BLOCK so QA must fail."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def run(self, spec, iteration, previous_code=None, qa_report=None) -> CodeArtifact:
        code = self.inner.run(spec, iteration, previous_code=previous_code, qa_report=qa_report)
        if iteration == 1:
            code = code.model_copy(
                update={"implementation_code": code.implementation_code.rstrip() + "\n\n" + BUG_BLOCK}
            )
        return code


# ---------- layout ----------
st.set_page_config(page_title="Multi-Agent Dev Squad", page_icon="🤖", layout="wide")
st.title("🤖 3-Agent Dev Squad")
st.caption(
    f"Spec Agent → Coder Agent → QA Agent (sandboxed pytest) · "
    f"loops until all tests pass or {MAX_ITERATIONS} cycles"
)

with st.sidebar:
    st.header("Settings")
    sample = st.selectbox("Sample request", list(SAMPLES))
    inject_bug = st.toggle(
        "🐞 Inject bug on iteration 1",
        help="Plants a known logic bug after the Coder's first attempt, "
        "so QA fails and the squad must self-heal on iteration 2.",
    )
    model = st.text_input("Model", value=DEFAULT_MODEL, help="Any chat model your OpenAI key can use.")
    st.divider()
    st.markdown(f"**Max iterations:** {MAX_ITERATIONS}")
    st.markdown("**Pass rule (code, not LLM):** pytest exit code 0 · ≥1 test passed · no skip/xfail")
    st.markdown("**Sandbox:** subprocess · list args (no shell) · 10 s timeout · temp dir · no API key in env")

request = st.text_area("Feature request", value=SAMPLES[sample], height=120)
run_clicked = st.button("Run squad", type="primary", disabled=not request.strip())

col_iter, col_status = st.columns(2)
iter_box = col_iter.empty()
status_box = col_status.empty()

tab_spec, tab_code, tab_qa, tab_time = st.tabs(
    ["📋 Spec Board", "💻 Coder Terminal", "🧪 QA Console", "🕒 Timeline"]
)
spec_box = tab_spec.empty()
code_box = tab_code.empty()
qa_box = tab_qa.empty()
time_box = tab_time.container()


# ---------- renderers ----------
def show_iteration(n: int) -> None:
    iter_box.metric("Iteration", f"{n} / {MAX_ITERATIONS}")


def show_status(key: str) -> None:
    status_box.metric("Convergence", STATUS.get(key, key))


def render_spec(spec: SpecArtifact) -> None:
    with spec_box.container():
        st.subheader(spec.feature_name)
        st.markdown("**Interfaces**")
        st.code(spec.interfaces, language="python")
        left, right = st.columns(2)
        left.markdown("**Requirements**")
        left.markdown("\n".join(f"- {r}" for r in spec.requirements))
        right.markdown(f"**Test cases ({len(spec.test_cases)})**")
        right.markdown("\n".join(f"- {t}" for t in spec.test_cases))


def render_code(code: CodeArtifact) -> None:
    with code_box.container():
        st.markdown(f"**Iteration {code.iteration}**")
        st.markdown("solution.py")
        st.code(code.implementation_code, language="python", line_numbers=True)
        st.markdown("test_solution.py")
        st.code(code.test_code, language="python", line_numbers=True)


def render_report(report: QAReport, iteration: int) -> None:
    with qa_box.container():
        icon = "🟢" if report.tests_passed else "🔴"
        passed = report.total_tests - report.failed_tests
        st.markdown(
            f"{icon} **{report.status}** · {passed}/{report.total_tests} passed · iteration {iteration}"
        )
        st.markdown("**Reviewer feedback**")
        st.markdown("\n".join(f"- {f}" for f in report.review_feedback) or "- All tests passed.")
        st.markdown("**pytest output (sandbox)**")
        st.code(report.execution_output or "(no output)", language="text")


def render_timeline_entry(
    iteration: int, status: str, failed: int, total: int, feedback: list[str], output: str = ""
) -> None:
    icon = "🟢" if status == "PASSED" else "🔴"
    with time_box.expander(f"{icon} Iteration {iteration}: {status} ({failed}/{total} failed)"):
        st.markdown("**QA feedback sent to the Coder**")
        st.markdown("\n".join(f"- {f}" for f in feedback) or "- All tests passed.")
        if status != "PASSED" and output:
            st.markdown("**Failure trace sent to the Coder (pytest output)**")
            st.code(output, language="text")


# ---------- orchestrator event hook ----------
def on_event(event: str, payload) -> None:
    state = st.session_state
    if event == "spec":
        render_spec(payload)
    elif event == "code":
        state["iteration"] = payload.iteration
        show_iteration(payload.iteration)
        show_status("running")
        render_code(payload)
        qa_box.info("QA Agent is running the tests in the sandbox…")
    elif event == "report":
        it = state.get("iteration", 1)
        render_report(payload, it)
        state.setdefault("reports", []).append((it, payload))
        render_timeline_entry(
            it, payload.status, payload.failed_tests, payload.total_tests,
            payload.review_feedback, payload.execution_output,
        )
    elif event == "done":
        state["result"] = payload
        show_status(payload.status)


# ---------- run / re-render ----------
if run_clicked:
    for key in ("result", "iteration", "reports"):
        st.session_state.pop(key, None)
    show_iteration(0)
    show_status("running")
    spec_box.info("Spec Agent is drafting the spec…")
    try:
        orch = Orchestrator(model=model.strip() or DEFAULT_MODEL, on_event=on_event)
        if inject_bug:
            orch.coder_agent = BugInjectingCoder(orch.coder_agent)
        orch.run(request)
    except Exception as exc:  # clean error instead of a stack trace
        status_box.error(f"Run failed: {type(exc).__name__}: {exc}")
elif "result" in st.session_state:
    result: OrchestrationResult = st.session_state["result"]
    show_iteration(result.iterations)
    show_status(result.status)
    render_spec(result.spec)
    if result.final_code:
        render_code(result.final_code)
    if result.final_report:
        render_report(result.final_report, result.iterations)
    for it, rep in st.session_state.get("reports", []):
        status = result.status if (it == result.iterations and not rep.tests_passed) else rep.status
        render_timeline_entry(
            it, status, rep.failed_tests, rep.total_tests, rep.review_feedback, rep.execution_output
        )
else:
    show_iteration(0)
    status_box.metric("Convergence", "—")
    spec_box.caption("Pick a sample or write a request, then click **Run squad**.")
