"""Sandbox tests (Tests 1-3): real subprocess runs, no API calls."""

from __future__ import annotations

import time

import pytest

from src.agents.reviewer_agent import ReviewerAgent
from src.sandbox import run_tests
from src.schemas import CodeArtifact

IMPL = "def add(a: int, b: int) -> int:\n    return a + b\n"


@pytest.fixture
def reviewer(monkeypatch: pytest.MonkeyPatch) -> ReviewerAgent:
    """Real QA agent; only the LLM diagnosis step is stubbed (no API key needed)."""
    agent = ReviewerAgent(client=object())
    monkeypatch.setattr(agent, "_diagnose", lambda code, spec, result: ["stub feedback"])
    return agent


def test_passing_execution(reviewer: ReviewerAgent) -> None:
    """Test 1: valid code + passing assertions -> exit_code 0 and tests_passed True."""
    tests = "from solution import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"

    result = run_tests(IMPL, tests)
    report = reviewer.run(CodeArtifact(implementation_code=IMPL, test_code=tests, iteration=1))

    assert result.exit_code == 0
    assert report.tests_passed is True
    assert report.status == "PASSED"


def test_failing_assertion_capture(reviewer: ReviewerAgent) -> None:
    """Test 2: assert 1 == 2 -> non-zero exit, trace captured, tests_passed False."""
    tests = "from solution import add\n\ndef test_add():\n    assert 1 == 2\n"

    result = run_tests(IMPL, tests)
    report = reviewer.run(CodeArtifact(implementation_code=IMPL, test_code=tests, iteration=1))

    assert result.exit_code != 0
    assert report.tests_passed is False
    assert report.status == "NEEDS_REVISION"
    assert "assert 1 == 2" in report.execution_output  # stack trace captured
    assert "test_solution.py" in report.execution_output


def test_infinite_loop_timeout() -> None:
    """Test 3: while True: pass is killed at the 10 s limit instead of hanging."""
    impl = "def spin() -> None:\n    while True:\n        pass\n"
    tests = "from solution import spin\n\ndef test_spin():\n    spin()\n"

    start = time.monotonic()
    result = run_tests(impl, tests, timeout=10)
    elapsed = time.monotonic() - start

    assert result.timed_out is True  # TimeoutExpired was raised and caught
    assert result.exit_code == -1
    assert result.success is False
    assert elapsed < 12  # killed at ~10 s, not left running
