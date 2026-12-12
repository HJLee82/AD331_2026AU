"""Sandboxed execution engine for generated code.

Each run gets a fresh ``tempfile.TemporaryDirectory``, a scrubbed environment
(no API keys or user site-packages leak in), a hard wall-clock timeout and,
on POSIX, CPU/memory/file-size rlimits.

NOTE: this is process-level isolation, not a security boundary equivalent to a
container/VM. For untrusted multi-tenant workloads, run this inside Docker,
gVisor or Firecracker as well.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 10
MAX_OUTPUT_CHARS = 8_000

SOLUTION_FILENAME = "solution.py"
TEST_FILENAME = "test_solution.py"

# Matches pytest summary fragments such as "3 passed", "1 failed", "2 errors".
_SUMMARY_RE = re.compile(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed)")


@dataclass(frozen=True, slots=True)
class SandboxResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    passed: int
    failed: int
    errors: int
    skipped: int = 0  # skipped + xfailed + xpassed

    @property
    def total(self) -> int:
        return self.passed + self.failed + self.errors

    @property
    def success(self) -> bool:
        # pytest exit code 0 == all collected tests passed; require >=1 test.
        return (
            self.exit_code == 0
            and not self.timed_out
            and self.passed > 0
            and self.skipped == 0
        )

    @property
    def combined_output(self) -> str:
        text = f"[exit_code={self.exit_code} timed_out={self.timed_out}]\n{self.stdout}"
        if self.stderr.strip():
            text += f"\n--- stderr ---\n{self.stderr}"
        return truncate(text)


def truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Keep head and tail of long output (the tail holds pytest's summary)."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [truncated {len(text) - limit} chars] ...\n{text[-half:]}"


def _parse_counts(output: str) -> tuple[int, int, int, int]:
    passed = failed = errors = skipped = 0
    for count, kind in _SUMMARY_RE.findall(output):
        n = int(count)
        if kind == "passed":
            passed = n
        elif kind == "failed":
            failed = n
        elif kind.startswith("error"):
            errors = n
        else:  # skipped / xfailed / xpassed
            skipped += n
    return passed, failed, errors, skipped


def _scrubbed_env(workdir: str) -> dict[str, str]:
    """Minimal environment: nothing secret (e.g. OPENAI_API_KEY) is inherited."""
    return {
        "PATH": os.defpath,
        "HOME": workdir,
        "TMPDIR": workdir,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8",
        "LANG": "C.UTF-8",
    }


def _limit_resources() -> None:  # pragma: no cover - runs in child process
    """POSIX-only rlimits applied in the child before exec."""
    import resource

    cpu = DEFAULT_TIMEOUT_SECONDS + 1
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024**2, 10 * 1024**2))
    if sys.platform.startswith("linux"):  # RLIMIT_AS is unreliable on macOS
        mem = 1024**3
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))


def run_tests(
    implementation_code: str,
    test_code: str,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> SandboxResult:
    """Write both files into an isolated temp dir and run pytest on them."""
    with tempfile.TemporaryDirectory(prefix="agent_sandbox_") as workdir:
        root = Path(workdir)
        (root / SOLUTION_FILENAME).write_text(implementation_code, encoding="utf-8")
        (root / TEST_FILENAME).write_text(test_code, encoding="utf-8")

        cmd = [
            sys.executable,
            "-m",
            "pytest",
            TEST_FILENAME,
            "-q",
            "--tb=short",
            "--no-header",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:asyncio",
            "--rootdir",
            workdir,
        ]
        preexec = _limit_resources if os.name == "posix" else None

        try:
            proc = subprocess.run(
                cmd,
                cwd=workdir,
                env=_scrubbed_env(workdir),
                capture_output=True,
                text=True,
                timeout=timeout,
                stdin=subprocess.DEVNULL,
                preexec_fn=preexec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            logger.warning("Sandbox timed out after %ss", timeout)
            out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return SandboxResult(
                exit_code=-1,
                stdout=truncate(out),
                stderr=truncate(err + f"\nTIMEOUT: execution exceeded {timeout}s."),
                timed_out=True,
                passed=0,
                failed=0,
                errors=0,
            )

        passed, failed, errors, skipped = _parse_counts(proc.stdout)
        return SandboxResult(
            exit_code=proc.returncode,
            stdout=truncate(proc.stdout),
            stderr=truncate(proc.stderr),
            timed_out=False,
            passed=passed,
            failed=failed,
            errors=errors,
            skipped=skipped,
        )
