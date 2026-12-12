"""Orchestration loop: Spec -> Coder -> QA -> (FAIL -> Coder w/ feedback) ...

Termination is strictly bounded by ``max_iterations`` (default 4). Agents only
see the spec plus the latest CodeArtifact/QAReport — never cumulative history.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from openai import OpenAI

from .agents import CoderAgent, ReviewerAgent, SpecAgent, get_client
from .agents import DEFAULT_MODEL
from .schemas import CodeArtifact, QAReport, QAStatus, SpecArtifact

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 4


@dataclass(slots=True)
class IterationRecord:
    """Compact per-iteration trace entry (no code, no raw output)."""

    iteration: int
    status: QAStatus
    total_tests: int
    failed_tests: int
    feedback: list[str]
    seconds: float


@dataclass(slots=True)
class OrchestrationResult:
    status: QAStatus
    spec: SpecArtifact
    final_code: CodeArtifact | None
    final_report: QAReport | None
    iterations: int
    trace: list[IterationRecord] = field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return self.status == "PASSED"


class Orchestrator:
    def __init__(
        self,
        max_iterations: int = MAX_ITERATIONS,
        model: str = DEFAULT_MODEL,
        client: OpenAI | None = None,
        on_event: Callable[[str, object], None] | None = None,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        self.max_iterations = max_iterations
        client = client or get_client()
        self.spec_agent = SpecAgent(client, model)
        self.coder_agent = CoderAgent(client, model)
        self.reviewer_agent = ReviewerAgent(client, model)
        self._on_event = on_event

    def run(self, user_request: str) -> OrchestrationResult:
        if not user_request.strip():
            raise ValueError("user_request must not be empty")

        logger.info("=== Spec phase ===")
        spec = self.spec_agent.run(user_request)
        self._emit("spec", spec)

        code: CodeArtifact | None = None
        report: QAReport | None = None
        trace: list[IterationRecord] = []

        for iteration in range(1, self.max_iterations + 1):
            logger.info("=== Iteration %d/%d ===", iteration, self.max_iterations)
            started = time.perf_counter()

            # State handed forward is ONLY the latest structured artifacts.
            code = self.coder_agent.run(spec, iteration, previous_code=code, qa_report=report)
            self._emit("code", code)
            report = self.reviewer_agent.run(code, spec)
            self._emit("report", report)

            trace.append(
                IterationRecord(
                    iteration=iteration,
                    status=report.status,
                    total_tests=report.total_tests,
                    failed_tests=report.failed_tests,
                    feedback=report.review_feedback,
                    seconds=round(time.perf_counter() - started, 2),
                )
            )

            if report.tests_passed:
                logger.info("PASSED on iteration %d (%d tests)", iteration, report.total_tests)
                result = OrchestrationResult("PASSED", spec, code, report, iteration, trace)
                self._emit("done", result)
                return result

        # Bound reached without a green suite.
        assert report is not None and code is not None
        report = report.model_copy(update={"status": "MAX_CYCLES_EXCEEDED"})
        trace[-1].status = "MAX_CYCLES_EXCEEDED"
        self._log_failure_trace(spec, trace, report)
        result = OrchestrationResult(
            "MAX_CYCLES_EXCEEDED", spec, code, report, self.max_iterations, trace
        )
        self._emit("done", result)
        return result

    def _emit(self, event: str, payload: object) -> None:
        """Optional UI hook; a broken callback must never kill the run."""
        if self._on_event is None:
            return
        try:
            self._on_event(event, payload)
        except Exception:  # noqa: BLE001
            logger.exception("on_event callback failed for %s", event)

    def _log_failure_trace(
        self, spec: SpecArtifact, trace: list[IterationRecord], report: QAReport
    ) -> None:
        lines = [f"MAX_CYCLES_EXCEEDED for '{spec.feature_name}' after {len(trace)} iterations:"]
        for rec in trace:
            lines.append(
                f"  #{rec.iteration} {rec.status} failed={rec.failed_tests}/{rec.total_tests} "
                f"({rec.seconds}s)"
            )
            lines.extend(f"      - {item}" for item in rec.feedback[:5])
        lines.append("Last execution output:\n" + report.execution_output)
        logger.error("\n".join(lines))


def run_squad(user_request: str, max_iterations: int = MAX_ITERATIONS) -> OrchestrationResult:
    """Convenience entry point."""
    return Orchestrator(max_iterations=max_iterations).run(user_request)


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    request = " ".join(sys.argv[1:]) or "Write a function that checks if a string is a palindrome."
    result = run_squad(request)
    print(f"\nStatus: {result.status} after {result.iterations} iteration(s)")
    if result.final_code:
        print("\n--- solution.py ---\n" + result.final_code.implementation_code)
