"""Spec Agent: turns a free-form request into a strongly typed SpecArtifact."""

from __future__ import annotations

import logging

from ..schemas import SpecArtifact
from . import BaseAgent

logger = logging.getLogger(__name__)


class SpecAgent(BaseAgent):
    name = "spec"
    temperature = 0.1
    system_prompt = """You are a senior software architect writing an executable specification.
Your output is consumed by a coding agent that must implement it in a single
Python module named `solution.py`, verified by pytest.

Rules:
- Focus strictly on architecture, edge cases and assertions. No prose fluff.
- requirements: atomic and verifiable; state input validation and the exact
  exception types raised for invalid input.
- test_cases: concrete, deterministic cases written as
  "<call> -> <expected result | raises ExceptionType>". Cover happy paths,
  boundaries (empty, zero, negative, very large, unicode), invalid types and
  idempotency where relevant. Aim for 8-15 cases.
- Expected values are the test oracle: compute each one step by step and
  double-check it. Prefer short inputs whose results are easy to verify by
  hand; never guess a large result.
- interfaces: exact Python 3.11 signatures with type hints and one-line
  docstrings for every public function/class in solution.py.
- Standard library only. No I/O, network, randomness or time dependence
  unless the request requires it.
"""

    def run(self, user_request: str) -> SpecArtifact:
        spec = self._complete(f"Feature request:\n{user_request.strip()}", SpecArtifact)
        logger.info(
            "[spec] %s: %d requirements, %d test cases",
            spec.feature_name,
            len(spec.requirements),
            len(spec.test_cases),
        )
        return spec
