"""Poster-only figures and image crops (A3 poster, 2026-11-13).

    cd MorphoSafety && ~/miniconda3/envs/mjx-warp/bin/python poster/make_figures.py

Writes into poster/assets/:
  speed_vs_cost_poster.pdf  the paper's speed-vs-cost plot (overnight_report.scatter)
                            for a mixed audience: five conditions, labels beside the
                            points instead of a legend, and print-size text
  task_still.png            the path-traced still of the speed-ranked ant straddling a
                            hazard (render_cycles.py --still 105 on the headline layout),
                            cropped to the ant and the field ahead
The paper's own figures are reused as they are; nothing here touches them.
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "analysis"))
import overnight_report as R  # noqa: E402

OUT = REPO / "poster" / "assets"
EVAL = REPO / "logs" / "cluster_results" / "report_root" / "eval"
STILL = REPO / "renders" / "teaser" / "paths" / "cd_speed_s2" / "still_behind_105.png"

# (condition prefix, label beside its mean, label offset in points, label alignment)
SHOWN = [
    ("nom", "Standard ant", (0, 9), "center"),
    ("fx_cd_speed", "Evolved body,\nsame training", (0, -12), "center"),
    ("cd_speed", "Co-design,\nspeed ranking", (0, 10), "center"),
    ("cd_ff", "Co-design,\nfeasibility first", (10, 0), "left"),
    ("cd_unc", "Co-design,\nno safety constraint", (-17, 0), "right"),
]


def speed_vs_cost() -> None:
    evals = {p.stem: json.loads(p.read_text()) for p in sorted(EVAL.glob("*.json"))}
    fig, ax = plt.subplots(figsize=(3.15, 2.36))
    for prefix, label, offset, ha in SHOWN:
        rs = R.runs_of(prefix, evals)
        c = np.array([evals[r]["pooled"]["cost"]["mean"] for r in rs])
        v = np.array([evals[r]["pooled"]["speed"]["mean"] for r in rs])
        col, mk = R.COLORS[prefix], R.MARKERS[prefix]
        ax.scatter(c, v, s=12, color=col, marker=mk, alpha=0.55, lw=0)
        (cm, cs), (vm, vs) = R.mean_se(c), R.mean_se(v)
        ax.errorbar(cm, vm, xerr=cs, yerr=vs, fmt=mk, ms=6.5, color=col, elinewidth=1.0, capsize=2,
                    mec="white", mew=0.9)
        va = "bottom" if offset[1] > 0 else "top" if offset[1] < 0 else "center"
        ax.annotate(label, (cm, vm), xytext=offset, textcoords="offset points", ha=ha, va=va,
                    fontsize=7.5, color=R.INK, linespacing=1.0)
    R.style(ax, fontsize=7.5)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 3.45)
    ax.axvline(R.BUDGET, ls="--", color=R.INK2, lw=0.8)
    ax.text(R.BUDGET + 0.15, 0.08, "budget", fontsize=7.5, color=R.INK2, va="bottom")
    # Which way is good, for readers who do not read scatter plots for a living.
    ax.annotate("faster and safer", xy=(9.5, 0.84), xytext=(11.9, 0.42), fontsize=7.5, color=R.INK2,
                ha="center", va="center", arrowprops=dict(arrowstyle="->", color=R.INK2, lw=0.8))
    ax.set_xlabel("Cost per crossing", fontsize=8, color=R.INK)
    ax.set_ylabel("Speed (m/s)", fontsize=8, color=R.INK)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "speed_vs_cost_poster.pdf")
    fig.savefig(OUT / "speed_vs_cost_poster.png", dpi=200)
    plt.close(fig)
    print("wrote", OUT / "speed_vs_cost_poster.pdf")


def task_still() -> None:
    im = Image.open(STILL)
    w, h = im.size
    # Keep the ant and the field ahead; drop most of the empty ground at the top.
    im.crop((0, int(0.37 * h), w, h)).save(OUT / "task_still.png")
    print("wrote", OUT / "task_still.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    speed_vs_cost()
    task_still()
