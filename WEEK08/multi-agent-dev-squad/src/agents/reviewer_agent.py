"""Reviewer/QA Agent: static checks + sandboxed pytest run -> QAReport."""

from __future__ import annotations

import ast
import logging

from pydantic import BaseModel, ConfigDict, Field

from ..sandbox import SOLUTION_FILENAME, TEST_FILENAME, SandboxResult, run_tests, truncate
from ..schemas import CodeArtifact, QAReport, SpecArtifact
from . import BaseAgent

logger = logging.getLogger(__name__)

# Modules generated code has no business importing for a pure-logic feature.
_SUSPICIOUS_MODULES = frozenset(
    {
        "subprocess", "socket", "shutil", "ctypes", "multiprocessing", "requests", "urllib",
        "os", "importlib", "builtins", "pty", "signal",
    }
)
_SUSPICIOUS_CALLS = frozenset({"eval", "exec", "__import__", "compile", "open", "breakpoint"})


class _ReviewOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_feedback: list[str] = Field(
        description="Concrete, prioritized fixes. Each item names the file, the "
        "failing test or function, the root cause and the exact change to make."
    )


def static_check(code: CodeArtifact) -> list[str]:
    """Syntax + safety + wiring checks. Returns blocking issues (empty == OK)."""
    issues: list[str] = []
    trees: dict[str, ast.AST] = {}
    for filename, source in (
        (SOLUTION_FILENAME, code.implementation_code),
        (TEST_FILENAME, code.test_code),
    ):
        if not source.strip():
            issues.append(f"{filename} is empty.")
            continue
        try:
            trees[filename] = ast.parse(source, filename=filename)
        except SyntaxError as exc:
            issues.append(f"SyntaxError in {filename} line {exc.lineno}: {exc.msg}")

    for filename, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                mods = {(node.module or "").split(".")[0]}
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in _SUSPICIOUS_CALLS
            ):
                issues.append(f"{filename} line {node.lineno}: forbidden call {node.func.id}().")
                continue
            else:
                continue
            for mod in mods & _SUSPICIOUS_MODULES:
                issues.append(f"{filename} line {node.lineno}: forbidden import '{mod}'.")

    test_tree = trees.get(TEST_FILENAME)
    if test_tree is not None:
        imports_solution = any(
            (isinstance(n, ast.ImportFrom) and n.module == "solution")
            or (isinstance(n, ast.Import) and any(a.name == "solution" for a in n.names))
            for n in ast.walk(test_tree)
        )
        has_tests = any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")
            for n in ast.walk(test_tree)
        )
        if not imports_solution:
            issues.append(f"{TEST_FILENAME} does not import from 'solution'.")
        if not has_tests:
            issues.append(f"{TEST_FILENAME} defines no test_* functions.")
    return issues


class ReviewerAgent(BaseAgent):
    name = "reviewer"
    temperature = 0.0
    system_prompt = """You are a meticulous QA engineer and code reviewer.
Given a spec, the code, and the pytest output, diagnose WHY tests fail.
Decide for each failure whether the bug is in solution.py or in the test
(a test that contradicts the spec is a test bug). Give at most 8 concise,
actionable fixes, most important first. Do not rewrite whole files.
"""

    def run(self, code: CodeArtifact, spec: SpecArtifact | None = None) -> QAReport:
        issues = static_check(code)
        if issues:
            logger.info("[reviewer] iteration %d: static check failed", code.iteration)
            return QAReport(
                tests_passed=False,
                total_tests=0,
                failed_tests=0,
                execution_output="Static analysis failed; tests were not executed.\n"
                + "\n".join(issues),
                review_feedback=issues,
                status="NEEDS_REVISION",
            )

        result = run_tests(code.implementation_code, code.test_code)
        output = result.combined_output
        failed = result.failed + result.errors

        # Deterministic gate: skip/xfail can't be used to dodge a failing test.
        if result.exit_code == 0 and result.skipped:
            return QAReport(
                tests_passed=False,
                total_tests=result.total,
                failed_tests=0,
                execution_output=output,
                review_feedback=[
                    f"{result.skipped} test(s) were skipped or marked xfail. Remove the "
                    "skip/xfail markers and fix the implementation instead."
                ],
                status="NEEDS_REVISION",
            )

        if result.success:
            logger.info("[reviewer] iteration %d: %d/%d passed", code.iteration, result.passed, result.total)
            return QAReport(
                tests_passed=True,
                total_tests=result.total,
                failed_tests=0,
                execution_output=output,
                review_feedback=[],
                status="PASSED",
            )

        logger.info(
            "[reviewer] iteration %d: FAILED (passed=%d failed=%d errors=%d timeout=%s exit=%d)",
            code.iteration,
            result.passed,
            result.failed,
            result.errors,
            result.timed_out,
            result.exit_code,
        )
        return QAReport(
            tests_passed=False,
            total_tests=result.total,
            failed_tests=failed,
            execution_output=output,
            review_feedback=self._diagnose(code, spec, result),
            status="NEEDS_REVISION",
        )

    def _diagnose(
        self, code: CodeArtifact, spec: SpecArtifact | None, result: SandboxResult
    ) -> list[str]:
        """LLM review of the failure; falls back to deterministic hints on error."""
        fallback = self._fallback_feedback(result)
        spec_block = ""
        if spec is not None:
            spec_block = (
                f"## Spec: {spec.feature_name}\n"
                + "\n".join(f"- {r}" for r in spec.requirements)
                + f"\n## Interfaces\n{spec.interfaces}\n\n"
            )
        prompt = (
            f"{spec_block}"
            f"## solution.py\n{code.implementation_code}\n\n"
            f"## test_solution.py\n{code.test_code}\n\n"
            f"## pytest output\n{truncate(result.combined_output, 4_000)}"
        )
        try:
            review = self._complete(prompt, _ReviewOutput)
        except Exception:  # noqa: BLE001 - review is best-effort
            logger.exception("[reviewer] LLM diagnosis failed; using fallback feedback")
            return fallback
        return (fallback[:1] if result.timed_out else []) + review.review_feedback[:8] or fallback

    @staticmethod
    def _fallback_feedback(result: SandboxResult) -> list[str]:
        if result.timed_out:
            return ["Execution exceeded the 10s timeout: remove infinite loops/blocking calls "
                    "and reduce test input sizes."]
        if result.total == 0:
            return ["pytest collected no tests or failed during collection/import; "
                    "check the import of 'solution' and module-level errors."]
        return [f"{result.failed + result.errors} test(s) failed; see execution_output."]
