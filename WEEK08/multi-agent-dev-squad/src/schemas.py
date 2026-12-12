"""Structured state & communication schemas shared by all agents.

Agents exchange ONLY these compact Pydantic objects — never raw chat
histories — which keeps every LLM call's context bounded.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

QAStatus = Literal["PASSED", "NEEDS_REVISION", "MAX_CYCLES_EXCEEDED"]


class SpecArtifact(BaseModel):
    """Output of the Spec Agent: a precise, testable feature contract."""

    model_config = ConfigDict(extra="forbid")

    feature_name: str = Field(description="Short snake_case name of the feature.")
    requirements: list[str] = Field(
        description="Atomic, verifiable functional requirements including error handling."
    )
    test_cases: list[str] = Field(
        description="Concrete test cases (input -> expected output/exception), "
        "covering happy paths, boundaries and edge cases."
    )
    interfaces: str = Field(
        description="Exact public Python signatures (with type hints and docstrings) "
        "that solution.py must expose."
    )


class CodeArtifact(BaseModel):
    """Output of the Coder Agent: the solution module plus its pytest suite."""

    model_config = ConfigDict(extra="forbid")

    implementation_code: str = Field(description="Full contents of solution.py.")
    test_code: str = Field(description="Full contents of test_solution.py (pytest).")
    iteration: int = Field(ge=1, description="1-based attempt number.")


class QAReport(BaseModel):
    """Output of the Reviewer/QA Agent."""

    model_config = ConfigDict(extra="forbid")

    tests_passed: bool
    total_tests: int = Field(ge=0)
    failed_tests: int = Field(ge=0)
    execution_output: str = Field(description="Truncated stdout/stderr of the test run.")
    review_feedback: list[str] = Field(
        description="Actionable, specific fixes for the Coder Agent."
    )
    status: QAStatus
