from pathlib import Path

p = Path("src/orchestrator.py")
src = p.read_text()

def swap(old, new):
    global src
    if src.count(old) != 1:
        raise SystemExit(f"STOP: not found exactly once:\n{old[:80]}")
    src = src.replace(old, new)

swap("import time\n", "import time\nfrom collections.abc import Callable\n")
swap("        client: OpenAI | None = None,\n    ) -> None:",
     "        client: OpenAI | None = None,\n"
     "        on_event: Callable[[str, object], None] | None = None,\n    ) -> None:")
swap("        self.reviewer_agent = ReviewerAgent(client, model)\n",
     "        self.reviewer_agent = ReviewerAgent(client, model)\n        self._on_event = on_event\n")
swap("        spec = self.spec_agent.run(user_request)\n",
     "        spec = self.spec_agent.run(user_request)\n        self._emit(\"spec\", spec)\n")
swap("            report = self.reviewer_agent.run(code, spec)\n",
     "            self._emit(\"code\", code)\n"
     "            report = self.reviewer_agent.run(code, spec)\n"
     "            self._emit(\"report\", report)\n")
swap('                return OrchestrationResult("PASSED", spec, code, report, iteration, trace)',
     '                result = OrchestrationResult("PASSED", spec, code, report, iteration, trace)\n'
     '                self._emit("done", result)\n'
     '                return result')
swap('        return OrchestrationResult(\n            "MAX_CYCLES_EXCEEDED", spec, code, report, self.max_iterations, trace\n        )',
     '        result = OrchestrationResult(\n            "MAX_CYCLES_EXCEEDED", spec, code, report, self.max_iterations, trace\n        )\n'
     '        self._emit("done", result)\n        return result')
swap("    def _log_failure_trace(",
     '''    def _emit(self, event: str, payload: object) -> None:
        """Optional UI hook; a broken callback must never kill the run."""
        if self._on_event is None:
            return
        try:
            self._on_event(event, payload)
        except Exception:  # noqa: BLE001
            logger.exception("on_event callback failed for %s", event)

    def _log_failure_trace(''')

p.write_text(src)
print("patched src/orchestrator.py")
