from pathlib import Path

def swap(path, old, new):
    p = Path(path); src = p.read_text()
    if src.count(old) != 1:
        raise SystemExit(f"STOP: not found exactly once in {path}:\n{old[:80]}")
    p.write_text(src.replace(old, new)); print(f"patched {path}")

swap("src/agents/spec_agent.py",
"  idempotency where relevant. Aim for 8-15 cases.\n",
"  idempotency where relevant. Aim for 8-15 cases.\n"
"- Expected values are the test oracle: compute each one step by step and\n"
"  double-check it. Prefer short inputs whose results are easy to verify by\n"
"  hand; never guess a large result.\n")

swap("src/sandbox.py",
'            "no:cacheprovider",\n',
'            "no:cacheprovider",\n            "-p",\n            "no:asyncio",\n')
