"""Orchestration tests (Tests 5-6) with stand-in agents: free, fast, deterministic."""

from __future__ import annotations

from src.orchestrator import Orchestrator
from src.schemas import CodeArtifact, QAReport, SpecArtifact

SPEC = SpecArtifact(
    feature_name="add",
    requirements=["add(a, b) returns a + b"],
    test_cases=["add(2, 3) -> 5"],
    interfaces="def add(a: int, b: int) -> int",
)


class FakeSpecAgent:
    def run(self, user_request: str) -> SpecArtifact:
        return SPEC


class FakeCoderAgent:
    def __init__(self) -> None:
        self.iterations: list[int] = []
        self.received_reports: list[QAReport | None] = []

    def run(self, spec, iteration, previous_code=None, qa_report=None) -> CodeArtifact:
        self.iterations.append(iteration)
        self.received_reports.append(qa_report)
        return CodeArtifact(
            implementation_code="def add(a, b):\n    return a + b\n",
            test_code="from solution import add\n",
            iteration=iteration,
        )


class FakeReviewerAgent:
    def __init__(self, passing: bool) -> None:
        self.passing = passing
        self.calls = 0

    def run(self, code: CodeArtifact, spec: SpecArtifact | None = None) -> QAReport:
        self.calls += 1
        if self.passing:
            return QAReport(tests_passed=True, total_tests=1, failed_tests=0,
                            execution_output="1 passed", review_feedback=[], status="PASSED")
        return QAReport(tests_passed=False, total_tests=1, failed_tests=1,
                        execution_output="1 failed", review_feedback=[f"fix attempt {code.iteration}"],
                        status="NEEDS_REVISION")


def make_squad(passing: bool) -> Orchestrator:
    squad = Orchestrator(client=object())  # client is never used: all agents are replaced
    squad.spec_agent = FakeSpecAgent()
    squad.coder_agent = FakeCoderAgent()
    squad.reviewer_agent = FakeReviewerAgent(passing)
    return squad


def test_clean_convergence() -> None:
    """Test 5: tests pass on iteration 1 -> PASSED immediately, no more iterations."""
    squad = make_squad(passing=True)

    result = squad.run("add two integers")

    assert result.status == "PASSED"
    assert result.iterations == 1
    assert squad.coder_agent.iterations == [1]
    assert squad.reviewer_agent.calls == 1
    assert len(result.trace) == 1


def test_iteration_boundary_enforcement() -> None:
    """Test 6: constant failures -> stops at exactly 4 with MAX_CYCLES_EXCEEDED."""
    squad = make_squad(passing=False)

    result = squad.run("add two integers")

    assert squad.max_iterations == 4
    assert result.status == "MAX_CYCLES_EXCEEDED"
    assert result.final_report.status == "MAX_CYCLES_EXCEEDED"
    assert result.iterations == 4
    assert squad.coder_agent.iterations == [1, 2, 3, 4]
    assert squad.reviewer_agent.calls == 4
    assert result.trace[-1].status == "MAX_CYCLES_EXCEEDED"
    # Context pruning: each revision gets only the LATEST QA report, not the history.
    received = squad.coder_agent.received_reports
    assert received[0] is None
    assert [r.review_feedback for r in received[1:]] == [["fix attempt 1"], ["fix attempt 2"], ["fix attempt 3"]]
