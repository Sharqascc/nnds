# Contribution rule (non-negotiable)

**Every change goes through GitHub. Nothing runs on a local machine or in Colab.**

Full details: `docs/WORKFLOW.md`.
Helper for Colab: `docs/colab_api_helper.py`.

## TL;DR

1. Write files to the repo via the GitHub Contents API. No `git clone`, no
   `git add`, no `Path.write_text`.
2. CI runs automatically on push (`ci.yml`). Lint, type-check, bandit,
   pytest with coverage floor, property tests.
3. Analysis modules run through `paper-analysis.yml`. Results are
   downloadable artifacts, not local files.
4. If CI fails, read the log via the API, patch, push again. Loop until
   green.
5. `main` is protected. Merging requires green CI. Admins cannot bypass.

## Why

One executor (GitHub Actions) means no drift between environments. Every
change is reproducible from its commit SHA alone. Nothing is lost when
the Colab runtime restarts.

<!-- coderabbit-retrigger -->

## Standing Rules

1. **`main.py` is the single entry point.** All runs (Colab, CI, local) must go through `main.py`. Do not introduce or use alternative top-level entry points (`run_colab.py`, raw `nnds` CLI, notebook cells) that bypass `main.py`'s orchestration.
2. **Triple-compute protocol.** Never trust a single way of computing something. Compute it 3 different ways. If all three agree, use the result (validated via `statistics.mean` as the standard answer key). If they disagree, you found a bug — rewrite the code before merging.
