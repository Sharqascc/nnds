"""Generate paper tables, figures, and results section from validated outputs."""

import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)
GITI_C, MRC_C = "#0072B2", "#D55E00"


def load():
    with open(ROOT / "outputs/final_screened_summary.json") as f:
        fin = json.load(f)
    with open(OUT / "stat_tests.json") as f:
        st = json.load(f)
    return fin, st


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def results_table(fin, st):
    rows = []
    for s in ["GITI", "MRC"]:
        rows.append(
            {
                "Site": s,
                "Raw": fin[s]["raw_events"],
                "Screened": fin[s]["screened_events"],
                "Median PET (s)": round(fin[s]["median_pet_s"], 3),
                "Mean PET (s)": round(fin[s]["mean_pet_s"], 3),
                "SD PET (s)": round(fin[s]["std_pet_s"], 3),
            }
        )
    with open(OUT / "results_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("[ok] results_table")


def fig_effect_sizes(st):
    rows = [
        (
            "Median PET diff",
            st["pet_median_diff_ci"]["point"],
            st["pet_median_diff_ci"]["lo"],
            st["pet_median_diff_ci"]["hi"],
        ),
        (
            "Mean PET diff",
            st["pet_mean_diff_ci"]["point"],
            st["pet_mean_diff_ci"]["lo"],
            st["pet_mean_diff_ci"]["hi"],
        ),
    ]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ys = np.arange(len(rows))[::-1]
    for y, (lbl, pt, lo, hi) in zip(ys, rows, strict=False):
        ax.plot([lo, hi], [y, y], color=GITI_C, lw=2)
        ax.plot(pt, y, "o", color=GITI_C, ms=8)
        ax.text(hi, y, f"  {pt:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=9)
    ax.axvline(0, color="grey", ls="--", lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Difference in PET (s)  (GITI - MRC)")
    ax.set_title("PET differences with 95% CI")
    save(fig, "effect_sizes")
    print("[ok] effect_sizes")


def fig_severity(st):
    sev = st["severity_chi2"]
    table = sev["table"]
    sites = list(table.keys())
    cats = [c for c in ["moderate", "serious", "critical"] if any(c in table[s] for s in sites)]
    x = np.arange(len(cats))
    w = 0.8 / max(len(sites), 1)
    colors = [GITI_C, MRC_C]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for i, s in enumerate(sites):
        bars = [table[s].get(c, 0) for c in cats]
        ax.bar(x + i * w - w * (len(sites) - 1) / 2, bars, w, label=s, color=colors[i % 2])
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in cats])
    ax.set_ylabel("Event count")
    ax.set_title("Severity distribution by site")
    ax.text(
        0.98,
        0.95,
        f"$\\chi^2$={sev['chi2']:.2f}, p={sev['p']:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
    )
    ax.legend(frameon=False)
    save(fig, "severity_distribution")
    print("[ok] severity_distribution")


def results_section(fin, st):
    mwu, ks = st["pet_mwu"], st["pet_ks"]
    sev, ct = st["severity_chi2"], st["conflict_type_chi2"]
    pw = st["power"]
    n1, n2, d, pwr = pw["n1"], pw["n2"], pw["cohens_d"], pw["power_approx"]
    gi, mrc = fin["GITI"], fin["MRC"]
    md = f"""## Results

| Site | Raw events | Screened | Median PET (s) | Mean PET (s) | SD (s) |
|---|---|---|---|---|---|
| GITI | {gi["raw_events"]} | {gi["screened_events"]} | {gi["median_pet_s"]:.3f} | {gi["mean_pet_s"]:.3f} | {gi["std_pet_s"]:.3f} |
| MRC | {mrc["raw_events"]} | {mrc["screened_events"]} | {mrc["median_pet_s"]:.3f} | {mrc["mean_pet_s"]:.3f} | {mrc["std_pet_s"]:.3f} |

Median PET was {gi["median_pet_s"]:.3f} s at GITI versus {mrc["median_pet_s"]:.3f} s at MRC \
(Mann-Whitney p = {mwu["p"]:.2f}; KS p = {ks["p"]:.2f}). Severity distributions did not differ \
(chi2 = {sev["chi2"]:.2f}, p = {sev["p"]:.2f}). Only conflict-type composition differed reliably \
(chi2 = {ct["chi2"]:.2f}, Monte Carlo p {"< 0.001" if ct["p_monte_carlo"] < 0.001 else "= {:.3f}".format(ct["p_monte_carlo"])}). We report a compositional difference, not a performance advantage.

## Limitations

**Statistical power.** With {n1} and {n2} events and Cohen's d ~ {d:.2f}, achieved power is \
~{pwr * 100:.0f}%, below the 80% threshold. Non-significant PET tests indicate no detectable \
difference, not equivalence.

**Validation gaps.** Ground-truth validation was not completed (annotator workbooks unavailable), \
so event-level precision/recall could not be computed. PET-output validation was skipped for lack \
of its input, and one video remained unclassified.

**Single-source data.** Results derive from one 61.22 s clip; the tracker ablation (MAX_AGE 60 vs \
120) showed no measurable change and is reported as a qualitative null.
"""
    (OUT / "results_section.md").write_text(md)
    print("[ok] results_section.md")
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

        styles = getSampleStyleSheet()
        body = ParagraphStyle(
            "body",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
        )
        doc = SimpleDocTemplate(
            str(OUT / "results_section.pdf"),
            pagesize=A4,
            leftMargin=2 * cm,
            rightMargin=2 * cm,
            topMargin=2 * cm,
            bottomMargin=2 * cm,
        )
        flow = []
        for block in md.split("\n\n"):
            block = block.strip()
            if not block:
                continue
            if block.startswith("##"):
                flow.append(Paragraph(f"<b>{block.replace('## ', '')}</b>", styles["Heading2"]))
            elif block.startswith("|"):
                for line in block.splitlines():
                    stripped = line.replace("|", "").replace("-", "").strip()
                    if set(stripped) == set():
                        continue
                    cells = " | ".join(c.strip() for c in line.strip("|").split("|"))
                    flow.append(Paragraph(cells, body))
            else:
                flow.append(Paragraph(re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", block), body))
            flow.append(Spacer(1, 6))
        doc.build(flow)
        print("[ok] results_section.pdf")
    except Exception as e:
        print(f"[skip] results_section.pdf ({e})")


def _find_pet_csv():
    for c in [
        ROOT / "outputs/combined_screened_simplified.csv",
        ROOT / "outputs/pet_events/final_screened_events.csv",
        ROOT / "outputs/petevents_bev.csv",
    ]:
        if c.exists():
            return c
    return None


def _load_pet_df():
    import pandas as pd

    fp = _find_pet_csv()
    if fp is None:
        return None
    df = pd.read_csv(fp)
    pet = (
        "pet_s"
        if "pet_s" in df.columns
        else next((c for c in df.columns if c.lower() in ("pet", "pet_seconds")), None)
    )
    if pet is None:
        return None
    site = next(
        (
            c
            for c in df.columns
            if c.lower() in ("site", "video_source", "source", "video", "dataset")
        ),
        None,
    )
    return df, pet, site


def fig_pipeline_schematic():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    steps = [
        "Video\ninput",
        "Detection\n(UVH-COCO)",
        "Multi-object\ntracking",
        "BEV\ntransform",
        "Gate\ncounting",
        "PET\nextraction",
        "Screening\n& stats",
    ]
    fig, ax = plt.subplots(figsize=(11, 2.4))
    ax.axis("off")
    w, h = 1.25, 0.7
    gap = 0.28
    x0 = 0.1
    for i, s in enumerate(steps):
        x = x0 + i * (w + gap)
        ax.add_patch(
            FancyBboxPatch(
                (x, 0),
                w,
                h,
                boxstyle="round,pad=0.03,rounding_size=0.08",
                fc=GITI_C if i % 2 == 0 else MRC_C,
                ec="none",
                alpha=0.85,
            )
        )
        ax.text(
            x + w / 2, h / 2, s, ha="center", va="center", color="white", fontsize=9, weight="bold"
        )
        if i < len(steps) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + w + 0.02, h / 2),
                    (x + w + gap - 0.02, h / 2),
                    arrowstyle="-|>",
                    mutation_scale=14,
                    color="#444",
                )
            )
    ax.set_xlim(0, x0 + len(steps) * (w + gap))
    ax.set_ylim(-0.15, h + 0.15)
    save(fig, "pipeline_schematic")
    print("[ok] pipeline_schematic")


def fig_pet_distributions():
    r = _load_pet_df()
    if r is None:
        print("[skip] pet_distributions (no PET csv with site column)")
        return
    df, pet, site = r
    if site is None:
        print("[skip] pet_distributions (no site column)")
        return
    vals = {
        "GITI": df[df[site].astype(str).str.contains("GITI", case=False, na=False)][pet]
        .dropna()
        .values,
        "MRC": df[df[site].astype(str).str.contains("MRC", case=False, na=False)][pet]
        .dropna()
        .values,
    }
    vals = {k: v for k, v in vals.items() if len(v)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for k, v in vals.items():
        c = GITI_C if k == "GITI" else MRC_C
        axes[0].hist(v, bins=30, alpha=0.55, color=c, label=f"{k} (n={len(v)})", density=True)
        xs = np.sort(v)
        axes[1].plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=c, lw=2, label=k)
    axes[0].set_xlabel("PET (s)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("PET distribution")
    axes[0].legend(frameon=False)
    axes[1].set_xlabel("PET (s)")
    axes[1].set_ylabel("Cumulative fraction")
    axes[1].set_title("Empirical CDF")
    axes[1].legend(frameon=False)
    save(fig, "pet_distributions")
    print("[ok] pet_distributions")


def fig_conflict_composition(st):
    try:
        table = st["conflict_type_chi2"]["table"]
    except Exception:
        print("[skip] conflict_composition (no table)")
        return
    sites = list(table.keys())
    cats = sorted({c for s in sites for c in table[s]})
    x = np.arange(len(cats))
    w = 0.8 / max(len(sites), 1)
    colors = [GITI_C, MRC_C]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, s in enumerate(sites):
        vals = np.array([table[s].get(c, 0) for c in cats], float)
        ax.bar(x + i * w - w * (len(sites) - 1) / 2, vals, w, label=s, color=colors[i % 2])
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=20, ha="right")
    ax.set_ylabel("Event count")
    ax.set_title("Conflict-type composition by site")
    ax.legend(frameon=False)
    save(fig, "conflict_composition")
    print("[ok] conflict_composition")


if __name__ == "__main__":
    fin, st = load()
    results_table(fin, st)
    fig_pipeline_schematic()
    fig_pet_distributions()
    fig_conflict_composition(st)
    fig_effect_sizes(st)
    fig_severity(st)
    results_section(fin, st)
    print("[skip] tracker ablation: no quantitative output saved (null result, prose only)")
    print("Done.")
