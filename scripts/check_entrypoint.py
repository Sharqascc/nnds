#!/usr/bin/env python3
"""Fail CI if a new top-level entry point outside main.py is introduced."""

import pathlib
import re
import sys

ALLOWED = {"main.py", "tests", "tools", "scripts", "examples", "benchmarks", "paper", "baselines"}
violations = []
for p in pathlib.Path(".").glob("*.py"):
    parts = p.parts
    if parts[0] in ALLOWED or p.name in ("conftest.py", "setup.py"):
        continue
    text = p.read_text(errors="ignore")
    if re.search(r"if __name__ == .__main__.:", text) or "argparse.ArgumentParser" in text:
        violations.append(str(p))
if violations:
    print("Entry-point guardrail violation — these files bypass main.py:")
    for v in violations:
        print(" -", v)
    sys.exit(1)
print("Entry-point guardrail passed.")
