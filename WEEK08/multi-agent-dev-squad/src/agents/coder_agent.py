"""Coder Agent: SpecArtifact (+ previous attempt & QAReport) -> CodeArtifact."""

from __future__ import annotations

import logging

from pydantic import BaseModel, ConfigDict, Field

from ..schemas import CodeArtifact, QAReport, SpecArtifact
from . import BaseAgent, strip_code_fences

logger = logging.getLogger(__name__)

# Caps on what is forwarded back to the model, to prevent token bloat.
_MAX_FEEDBACK_ITEMS = 10
_MAX_EXEC_OUTPUT_CHARS = 3_000


class _CoderOutput(BaseModel):
    """LLM-facing shape; `iteration` is owned by the orchestrator, not the model."""

    model_config = ConfigDict(extra="forbid")

    implementation_code: str = Field(description="Complete contents of solution.py.")
    test_code: str = Field(description="Complete contents of test_solution.py.")


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


class CoderAgent(BaseAgent):
    name = "coder"
    temperature = 0.2
    system_prompt = """You are an expert Python 3.11 engineer.
Produce two files:
1. solution.py — implements EXACTLY the interfaces in the spec. Type hints,
   docstrings, standard library only, no top-level side effects, no input(),
   no network or file I/O.
2. test_solution.py — a pytest suite that imports from `solution`
   (e.g. `from solution import ...`). One test per spec test case; use
   pytest.raises for error cases and pytest.mark.parametrize where it helps.
   Tests must be deterministic and finish well under 10 seconds total.

Return raw source code only — no markdown fences.
When revising, fix the root cause reported by QA. If a test itself asserts
something that contradicts the spec, fix the test; never weaken assertions
just to make them pass.
"""

    def run(
        self,
        spec: SpecArtifact,
        iteration: int,
        previous_code: CodeArtifact | None = None,
        qa_report: QAReport | None = None,
    ) -> CodeArtifact:
        prompt = self._build_prompt(spec, previous_code, qa_report)
        out = self._complete(prompt, _CoderOutput)
        artifact = CodeArtifact(
            implementation_code=strip_code_fences(out.implementation_code),
            test_code=strip_code_fences(out.test_code),
            iteration=iteration,
        )
        logger.info(
            "[coder] iteration %d: solution=%d chars, tests=%d chars",
            iteration,
            len(artifact.implementation_code),
            len(artifact.test_code),
        )
        return artifact

    @staticmethod
    def _build_prompt(
        spec: SpecArtifact,
        previous_code: CodeArtifact | None,
        qa_report: QAReport | None,
    ) -> str:
        parts = [
            f"# Feature: {spec.feature_name}",
            f"## Requirements\n{_bullets(spec.requirements)}",
            f"## Test cases\n{_bullets(spec.test_cases)}",
            f"## Interfaces\n{spec.interfaces}",
        ]
        # Only the LATEST attempt + LATEST QA summary are forwarded — never history.
        if previous_code is not None and qa_report is not None:
            feedback = qa_report.review_feedback[:_MAX_FEEDBACK_ITEMS]
            output = qa_report.execution_output[-_MAX_EXEC_OUTPUT_CHARS:]
            parts += [
                f"## Previous attempt (iteration {previous_code.iteration}) — FAILED QA",
                f"### solution.py\n{previous_code.implementation_code}",
                f"### test_solution.py\n{previous_code.test_code}",
                (
                    f"## QA report\nstatus={qa_report.status} "
                    f"total={qa_report.total_tests} failed={qa_report.failed_tests}"
                ),
                f"### Reviewer feedback\n{_bullets(feedback) or '- (none)'}",
                f"### Test output (tail)\n{output}",
                "Revise both files to address every issue above.",
            ]
        return "\n\n".join(parts)
