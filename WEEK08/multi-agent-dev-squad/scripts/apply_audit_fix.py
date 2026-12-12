from pathlib import Path

def patch(path, pairs):
    p = Path(path); src = p.read_text()
    for old, new in pairs:
        if src.count(old) != 1:
            raise SystemExit(f"STOP: not found exactly once in {path}:\n{old[:80]}")
        src = src.replace(old, new)
    p.write_text(src); print(f"patched {path}")

patch("src/sandbox.py", [
("    errors: int\n\n    @property\n    def total",
 "    errors: int\n    skipped: int = 0  # skipped + xfailed + xpassed\n\n    @property\n    def total"),
("        return self.exit_code == 0 and not self.timed_out and self.passed > 0",
 "        return (\n            self.exit_code == 0\n            and not self.timed_out\n"
 "            and self.passed > 0\n            and self.skipped == 0\n        )"),
('''def _parse_counts(output: str) -> tuple[int, int, int]:
    passed = failed = errors = 0
    for count, kind in _SUMMARY_RE.findall(output):
        n = int(count)
        if kind == "passed":
            passed = n
        elif kind == "failed":
            failed = n
        elif kind.startswith("error"):
            errors = n
    return passed, failed, errors''',
'''def _parse_counts(output: str) -> tuple[int, int, int, int]:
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
    return passed, failed, errors, skipped'''),
("        passed, failed, errors = _parse_counts(proc.stdout)",
 "        passed, failed, errors, skipped = _parse_counts(proc.stdout)"),
("            errors=errors,\n        )",
 "            errors=errors,\n            skipped=skipped,\n        )"),
])

patch("src/agents/reviewer_agent.py", [
('{"subprocess", "socket", "shutil", "ctypes", "multiprocessing", "requests", "urllib"}',
 '{\n        "subprocess", "socket", "shutil", "ctypes", "multiprocessing", "requests", "urllib",\n'
 '        "os", "importlib", "builtins", "pty", "signal",\n    }'),
('_SUSPICIOUS_CALLS = frozenset({"eval", "exec", "__import__", "compile"})',
 '_SUSPICIOUS_CALLS = frozenset({"eval", "exec", "__import__", "compile", "open", "breakpoint"})'),
("        if result.success:\n            logger.info",
 '''        # Deterministic gate: skip/xfail can't be used to dodge a failing test.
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
            logger.info'''),
])
