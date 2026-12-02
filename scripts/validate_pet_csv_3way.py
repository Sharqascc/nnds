"""Validate PET CSV row count three independent ways."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pandas as pd

# Raise the csv field-size limit to a safe large value (2^31 - 1)
csv.field_size_limit(2**31 - 1)


def count_with_pandas(path: Path) -> int:
    df = pd.read_csv(path)
    return len(df)


def count_with_csv_module(path: Path) -> int:
    with path.open(newline="") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        return sum(1 for _ in reader)


def count_with_raw_lines(path: Path) -> int:
    with path.open("rb") as f:
        lines = f.readlines()
    return max(0, len(lines) - 1)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python scripts/validate_pet_csv_3way.py PET_CSV")
        return 2
    path = Path(sys.argv[1]).resolve()
    print(f"csv.field_size_limit = {csv.field_size_limit()}")
    results = {
        "pandas": count_with_pandas(path),
        "csv_module": count_with_csv_module(path),
        "raw_lines_minus_header": count_with_raw_lines(path),
    }
    values = set(results.values())
    status = "AGREE" if len(values) == 1 else "DISAGREE"
    print(json.dumps({"file": str(path), "status": status, **results}, indent=2))
    return 0 if status == "AGREE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
