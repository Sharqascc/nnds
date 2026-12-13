#!/usr/bin/env python3
"""Retired: this script used to write a placeholder table of zeros.

The paper's results table is built from real data by
paper/analysis/make_paper_figures.py (run `python main.py --reproduce-paper`).
"""

import sys


def main() -> int:
    print(
        "generate_results_table.py is retired: it only wrote hardcoded zeros.\n"
        "Use `python main.py --reproduce-paper` (paper/analysis/make_paper_figures.py).",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
