from src.agents.reviewer_agent import ReviewerAgent, static_check
from src.sandbox import run_tests
from src.schemas import CodeArtifact

reviewer = ReviewerAgent(client=object())  # no API calls on these paths

# Flaw 1: buggy add() + its failing test marked skip
buggy = "def add(a, b):\n    return a - b\n"
skip_tests = (
    "import pytest\nfrom solution import add\n\n"
    "@pytest.mark.skip\ndef test_add():\n    assert add(2, 3) == 5\n\n"
    "def test_zero():\n    assert add(0, 0) == 0\n"
)
r = run_tests(buggy, skip_tests)
rep = reviewer.run(CodeArtifact(implementation_code=buggy, test_code=skip_tests, iteration=1))
print(f"[Flaw 1] skip loophole -> exit={r.exit_code} success={r.success} status={rep.status}")

# Flaw 2: test runs a shell command through os.popen (harmless echo)
good = "def add(a, b):\n    return a + b\n"
escape_tests = (
    "import os\nfrom solution import add\n\n"
    "def test_add():\n    assert add(2, 3) == 5\n\n"
    "def test_shell():\n    assert 'SHELL_RAN' in os.popen('echo SHELL_RAN').read()\n"
)
art = CodeArtifact(implementation_code=good, test_code=escape_tests, iteration=1)
rep2 = reviewer.run(art)
print(f"[Flaw 2] static_check issues={static_check(art)} -> status={rep2.status} (shell command executed)")
