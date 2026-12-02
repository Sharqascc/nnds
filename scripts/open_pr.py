#!/usr/bin/env python3
"""Open a PR from the current branch to main using GH_TOKEN."""

import json
import os
import subprocess
import sys
import urllib.request


def main():
    token = os.environ.get("GH_TOKEN")
    if not token:
        sys.exit("GH_TOKEN not set")
    branch = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if branch == "main":
        sys.exit("Already on main; checkout a feature branch first")
    title = "feat: self-validating run summary (3-way checks) integrated into main.py"
    body = """## Summary
- Adds scripts/summarize_run.py: computes PET events, detections, segments, unique tracks, and video duration each 3 independent ways.
- Writes run_summary.json next to the outputs.
- Fails loudly (non-zero exit) if any 3-way check disagrees.
- main.py calls the summarizer after every run (smoke and full), passing the video path it already uses.
- Fixes PET CSV selection to prefer petevents*.csv over stale annotation files.
- Fixes duration method 2 to measure total duration (last PTS + 1 frame).
- Replaces hardcoded 1837 frame count with a decoded count.

## Smoke test result
All 5 metrics AGREE across 3 methods:
- PET events: 1
- Detections: 2,671
- Segments: 82
- Unique tracks: 76
- Video duration: 61.22 s
"""
    data = json.dumps({"title": title, "head": branch, "base": "main", "body": body}).encode()
    req = urllib.request.Request(
        "https://api.github.com/repos/Sharqascc/nnds/pulls",
        data=data,
        headers={"Authorization": f"token {token}", "Accept": "application/vnd.github+json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as r:  # nosec B310 - hardcoded GitHub API URL, not user input
            pr = json.load(r)
            print("PR created:", pr["html_url"])
    except urllib.error.HTTPError as e:
        print("Error:", e.read().decode())
        sys.exit(1)


if __name__ == "__main__":
    main()
