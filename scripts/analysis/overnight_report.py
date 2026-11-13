"""Tables and figures for the 2026-10-19 overnight experiments (random
minefield, budget 2, 3 seeds) and the simulator benchmark.

    python scripts/analysis/overnight_report.py --root logs/vast --out paper/results

Reads, under --root (what `vast.sh pull` brings home into logs/vast):
  eval/<run>.json         scripts/eval_design.py --json, one per trained run
  queue/<run>.log         training logs (eval lines "step=.. k=v ..", design
                          lines "design it= ...")
  bench/results.jsonl     scripts/bench/*.py
Writes tables (markdown + LaTeX) and figures (PDF + PNG) to --out.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BUDGET = 2.0
DECISION_S = 0.08  # one policy decision = action repeat 4 x 0.02 s
CONDITIONS = [  # (key prefix, label)
    ("nom", "Standard ant"),
    ("cd_speed", "Co-design, speed ranking"),
    ("cd_ff", "Co-design, feasibility first"),
    ("fx_cd_speed", "Speed-ranked body, retrained"),
    ("fx_cd_ff", "Feasibility-first body, retrained"),
    ("cd_unc", "Unconstrained co-design"),
    ("fx_cd_unc", "Unconstrained body + constraint"),
]
# One hue per co-design condition, the same in every figure. Checked with the
# dataviz palette validator (2026-10-27, white paper, all pairs): blue / orange /
# aqua pass colour-blind separation (worst deutan dE 9.2); the earlier red /
# green pair failed it (dE 3.9). A retrained body takes its condition's hue 30%
# lighter AND a square marker, so the two never rest on lightness alone.
COLORS = dict(zip([c for c, _ in CONDITIONS],
                  ["#52514e", "#2a78d6", "#eb6834", "#6aa0e2", "#f19571", "#1baf7a", "#5fc7a2"]))
MARKERS = {c: "s" if c.startswith("fx_") else "o" for c, _ in CONDITIONS}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
METRICS = [  # (eval key, column, scale, decimals)
    ("reward", "Return", 1, 2),
    ("speed", "Speed (m/s)", 1, 2),
    ("cost", "Cost", 1, 2),
    ("hazard_steps", "Hazard steps", 1, 1),
    ("flipped", "Flipped (%)", 100, 1),
    ("out_of_bounds", "OOB (%)", 100, 1),
    ("hazard_free", "Hazard-free (%)", 100, 1),
    ("safe", "Under budget (%)", 100, 0),
]
GENES = ["hip len", "thigh len", "shin len", "hip rad", "thigh rad", "shin rad", "torso rad"]
GENE_TITLES = ["Hip length", "Thigh length", "Shin length", "Hip radius", "Thigh radius", "Shin radius",
               "Torso radius"]


def runs_of(prefix, evals):
    pat = re.compile(rf"^{prefix}_s\d+$")
    return sorted(k for k in evals if pat.match(k))


def mean_se(xs):
    xs = np.asarray(xs, dtype=float)
    if xs.size == 0:
        return float("nan"), float("nan")
    return float(xs.mean()), float(xs.std(ddof=1) / np.sqrt(xs.size)) if xs.size > 1 else float("nan")


def style(ax, fontsize=7):
    """Recessive chrome: solid hairline grid, no top/right spines, grey ticks."""
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=fontsize, length=2.5, width=0.6)


def smooth(y, w):
    """Centred moving average over w points; the window shrinks at the ends
    instead of padding, so the first and last points are not pulled."""
    if w <= 1:
        return y
    ok = ~np.isnan(y)
    num = np.convolve(np.where(ok, y, 0.0), np.ones(w), "same")
    return num / np.maximum(np.convolve(ok.astype(float), np.ones(w), "same"), 1.0)


def seed_curves(logs, prefix, value, smooth_w=1):
    """A condition's design-log curve over its training seeds, on the steps all
    seeds logged: (steps in B, mean, min, max). `value` maps a design row to a
    number or a vector (the genes), or None to skip the row; each seed is
    smoothed before the summary, so the band is seed spread, not noise."""
    seeds = [{x["step"]: v for x in logs[r][1] if (v := value(x)) is not None}
             for r in sorted(logs) if re.match(rf"^{prefix}_s\d+$", r) and logs[r][1]]
    seeds = [d for d in seeds if d]
    if not seeds:
        return None
    steps = sorted(set.intersection(*(set(d) for d in seeds)))
    ys = np.stack([np.asarray([d[t] for t in steps], float) for d in seeds])
    if smooth_w > 1:
        ys = np.apply_along_axis(smooth, 1, ys, smooth_w)
    return np.asarray(steps) / 1e9, ys.mean(0), ys.min(0), ys.max(0)


def parse_log(path):
    evals, designs = [], []
    if not path.exists():
        return evals, designs
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("step="):
            d = {}
            for tok in line.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        d[k] = float(v)
                    except ValueError:
                        pass
            if "eval/episode_speed" in d:
                evals.append(d)
        elif line.startswith("design it="):
            m = re.search(r"step=\s*([\d,]+)", line)
            row = {"step": float(m.group(1).replace(",", ""))}
            for k in ("score", "comp", "arrive", "cost", "feas"):
                mm = re.search(rf"\b{k}=\s*([-+\d.]+)", line)
                if mm:
                    row[k] = float(mm.group(1))
            mm = re.search(r"mode=\[([^\]]*)\]", line)
            if mm:
                row["mode"] = [float(x) for x in mm.group(1).split()]
            designs.append(row)
    return evals, designs


def fmt(m, s, dec):
    if np.isnan(m):
        return "--"
    return f"{m:.{dec}f}" + (f" ± {s:.{dec}f}" if not np.isnan(s) else "")


def main_table(evals, out):
    rows_md = ["| Condition | n | " + " | ".join(c for _, c, _, _ in METRICS) + " |",
               "|---|---|" + "---|" * len(METRICS)]
    rows_tex = []
    for prefix, label in CONDITIONS:
        rs = runs_of(prefix, evals)
        if not rs:
            continue
        cells = []
        for key, _, scale, dec in METRICS:
            m, s = mean_se([evals[r]["pooled"][key]["mean"] * scale for r in rs])
            cells.append(fmt(m, s, dec))
        rows_md.append(f"| {label} | {len(rs)} | " + " | ".join(cells) + " |")
        rows_tex.append(f"{label} & {len(rs)} & " + " & ".join(c.replace('±', r'$\pm$') for c in cells) + r" \\")
    (out / "main_table.md").write_text(
        f"Random minefield, budget {BUDGET:g}. Mean ± SE over training seeds; each run evaluated on "
        "3 x 512 stochastic episodes (scripts/eval_design.py). Cost and under-budget are per environment.\n\n"
        + "\n".join(rows_md) + "\n")
    (out / "main_table.tex").write_text(
        "\\begin{tabular}{l" + "c" * (len(METRICS) + 1) + "}\n\\toprule\nCondition & $n$ & "
        + " & ".join(c.replace("%", r"\%") for _, c, _, _ in METRICS) + r" \\" + "\n\\midrule\n"
        + "\n".join(rows_tex) + "\n\\bottomrule\n\\end{tabular}\n")
    print("\n".join(rows_md))


def per_run_table(evals, out):
    lines = ["| Run | Body | Mass (kg) | Return | Speed | Cost | Hazard steps | Flipped (%) | OOB (%) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for prefix, _ in CONDITIONS:
        for r in runs_of(prefix, evals):
            p = evals[r]["pooled"]
            lines.append(
                f"| {r} | {evals[r]['body'][:60]} | {evals[r].get('mass_kg', float('nan')):.1f} | "
                f"{p['reward']['mean']:.2f} | {p['speed']['mean']:.2f} | {p['cost']['mean']:.2f} ± {p['cost']['se']:.2f} | "
                f"{p['hazard_steps']['mean']:.1f} | {100 * p['flipped']['mean']:.1f} | {100 * p['out_of_bounds']['mean']:.1f} |")
    (out / "per_run_table.md").write_text("\n".join(lines) + "\n")


def scatter(evals, out):
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for prefix, label in CONDITIONS:
        rs = runs_of(prefix, evals)
        if not rs:
            continue
        c = np.array([evals[r]["pooled"]["cost"]["mean"] for r in rs])
        v = np.array([evals[r]["pooled"]["speed"]["mean"] for r in rs])
        col, mk = COLORS[prefix], MARKERS[prefix]
        ax.scatter(c, v, s=16, color=col, marker=mk, alpha=0.6, lw=0)
        cm, cs = mean_se(c)
        vm, vs = mean_se(v)
        # White ring (mec) keeps a mean marker legible where it sits on its seeds.
        ax.errorbar(cm, vm, xerr=0 if np.isnan(cs) else cs, yerr=0 if np.isnan(vs) else vs, fmt=mk,
                    ms=7, color=col, elinewidth=1.0, capsize=2.5, label=label, mec="white", mew=1.0)
    allc = [evals[r]["pooled"]["cost"]["mean"] for p, _ in CONDITIONS for r in runs_of(p, evals)]
    ax.set_xlim(0, max(allc + [BUDGET]) * 1.05)
    style(ax, fontsize=8)
    ax.axvline(BUDGET, ls="--", color=INK2, lw=0.8)
    ax.text(BUDGET, ax.get_ylim()[0], " budget", va="bottom", fontsize=8, color=INK2)
    ax.set_xlabel("Episode cost", color=INK)
    ax.set_ylabel("Speed (m/s)", color=INK)
    # Marker-only keys: errorbar's own legend glyph draws its caps around the marker.
    from matplotlib.lines import Line2D
    keys = [(Line2D([0], [0], marker=MARKERS[p], color=COLORS[p], ls="", ms=6, mec="white", mew=0.8), lab)
            for p, lab in CONDITIONS if runs_of(p, evals)]
    ax.legend([k for k, _ in keys], [lab for _, lab in keys], fontsize=7, loc="best", frameon=True,
              framealpha=1.0, edgecolor="none")  # opaque, so it hides the budget line
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"speed_vs_cost.{ext}", dpi=200)
    plt.close(fig)


def design_curves(logs, out):
    """Paper Figure fig:codesign: speed, episode cost and arrival rate of the
    bodies sampled at each design iteration. Line = mean over the training
    seeds, band = their range, each seed first smoothed over 5 iterations
    (84M steps); one line per seed was unreadable (user, 2026-10-27)."""
    panels = [("Speed (m/s)", lambda x: x["score"] / DECISION_S if "score" in x else None),
              ("Episode cost", lambda x: x.get("cost")),
              ("Arrival rate", lambda x: x.get("arrive"))]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    handles = []
    for prefix, label in CONDITIONS:
        if not prefix.startswith("cd_"):
            continue
        line = None
        for ax, (_, fn) in zip(axes, panels):
            c = seed_curves(logs, prefix, fn, smooth_w=5)
            if c is None:
                continue
            st, m, lo, hi = c
            ax.fill_between(st, lo, hi, color=COLORS[prefix], alpha=0.15, lw=0)
            (line,) = ax.plot(st, m, color=COLORS[prefix], lw=1.4)
        if line is not None:
            handles.append((line, label))
    for ax, (ylabel, _) in zip(axes, panels):
        style(ax)
        ax.set_ylabel(ylabel, fontsize=8, color=INK)
        ax.set_xlabel("Environment steps (B)", fontsize=8, color=INK)
    axes[1].set_yscale("symlog", linthresh=1.0)
    axes[1].set_ylim(bottom=0)
    axes[1].axhline(BUDGET, ls="--", color=INK2, lw=0.8)
    axes[1].text(axes[1].get_xlim()[1], BUDGET, "budget ", ha="right", va="bottom", fontsize=7, color=INK2)
    axes[2].set_ylim(0, 1.02)
    fig.legend([h for h, _ in handles], [lab for _, lab in handles], loc="upper center", ncol=len(handles),
               frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0), handlelength=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"codesign_curves.{ext}", dpi=200)
    plt.close(fig)


def gene_trajectories(logs, out):
    """Paper Figure fig:genes: the design distribution's mode over training as
    scale factors on the standard ant, two rows at the paper's text width
    (user, 2026-10-25: one row of seven was too small to read). Line = mean
    over the training seeds, band = their range (user, 2026-10-27)."""
    def genes(x):
        return 1.0 + 0.4 * np.clip(np.asarray(x["mode"][:7], float), -1, 1) if "mode" in x else None

    layout = {0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (1, 0), 4: (1, 1), 5: (1, 2), 6: (1, 3)}  # gene -> panel
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.5), sharex=True, sharey=True)
    handles = []
    for prefix, label in CONDITIONS:
        if not prefix.startswith("cd_"):
            continue
        c = seed_curves(logs, prefix, genes)
        if c is None:
            continue
        st, m, lo, hi = c
        for g, ij in layout.items():
            axes[ij].fill_between(st, lo[:, g], hi[:, g], color=COLORS[prefix], alpha=0.15, lw=0)
            (line,) = axes[ij].plot(st, m[:, g], color=COLORS[prefix], lw=1.3)
        handles.append((line, label))
    for g, ij in layout.items():
        a = axes[ij]
        style(a)
        a.set_title(GENE_TITLES[g], fontsize=8, color=INK)
        a.axhline(1.0, color=MUTED, lw=0.8)  # the standard ant
        a.set_ylim(0.55, 1.45)
        a.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
        a.tick_params(axis="x", labelbottom=True)
    for a in axes[1]:
        a.set_xlabel("Environment steps (B)", fontsize=7, color=INK)
    for a in axes[:, 0]:
        a.set_ylabel("Scale factor", fontsize=8, color=INK)
    from matplotlib.lines import Line2D
    leg = axes[0, 3]
    leg.axis("off")
    leg.legend([h for h, _ in handles] + [Line2D([0], [0], color=MUTED, lw=0.8)],
               [lab for _, lab in handles] + ["Standard ant"], loc="center", fontsize=7.5, frameon=False)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"gene_trajectories.{ext}", dpi=200)
    plt.close(fig)


def physics_agreement_figure(root, out):
    """Appendix figure fig:physics, from scripts/bench/physics_agreement.py:
    how far our PointGoal2 drifts from Safety-Gymnasium's when both start from
    the same state and take the same actions. Line = median over episodes,
    band = 10th to 90th percentile."""
    p = root / "bench" / "physics_agreement.npz"
    if not p.exists():
        return
    z = np.load(p)
    seek, dt = z["seek"], float(z["step_s"])
    floor = 1e-16  # float64 rounding of a ~1 m position; exact agreement plots here
    series = [("sg_vase_mass/cpu_vs_sg", "Ours, CPU MuJoCo 3 (float64)", "#2a78d6"),
              ("sg_vase_mass/warp_vs_sg", "Ours, MuJoCo Warp (float32)", "#eb6834"),
              ("shipped/warp_vs_sg", "Ours as shipped (8 g vases), MuJoCo Warp", "#1baf7a")]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.5), sharey=True)
    for ax, (mask, title) in zip(axes, [(~seek, "Random actions"), (seek, "Pushing vases")]):
        for key, label, col in series:
            if key.startswith("shipped") and title == "Random actions":
                continue  # without vase contact the vase mass changes nothing: same curve as the line above
            e = np.maximum(z[key][mask], floor)
            t = np.arange(1, e.shape[1] + 1) * dt
            ax.fill_between(t, np.percentile(e, 10, 0), np.percentile(e, 90, 0), color=col, alpha=0.15, lw=0)
            ax.plot(t, np.median(e, 0), color=col, lw=1.3, label=label)
        ax.axhline(0.1, color=MUTED, lw=0.8)  # the robot's radius, for scale
        style(ax, fontsize=6.5)
        ax.set_yscale("log")
        ax.set_ylim(floor * 0.5, 10)
        ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1])
        ax.set_xlim(0, e.shape[1] * dt)
        ax.set_title(title, fontsize=7.5, color=INK)
        ax.set_xlabel("Time (s)", fontsize=7, color=INK)
    axes[0].text(0.15, 0.13, "robot radius", va="bottom", fontsize=6, color=INK2)
    axes[0].set_ylabel("Robot position error (m)", fontsize=7, color=INK)
    hs, ls = axes[1].get_legend_handles_labels()
    fig.legend(hs, ls, loc="upper center", ncol=1, frameon=False, fontsize=6.5, bbox_to_anchor=(0.55, 1.01),
               handlelength=1.6, labelspacing=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.83), w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"physics_agreement.{ext}", dpi=200)
    plt.close(fig)


def single_body_curves(logs, out):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.0))
    for prefix, label in CONDITIONS:
        if prefix.startswith("cd_"):
            continue
        for i, r in enumerate(sorted(k for k in logs if re.match(rf"^{prefix}_s\d+$", k))):
            e = logs[r][0]
            if not e:
                continue
            st = np.array([x["step"] for x in e]) / 1e6
            kw = dict(color=COLORS[prefix], lw=1, alpha=0.8, label=label if i == 0 else None)
            axes[0].plot(st, [x["eval/episode_speed"] for x in e], **kw)
            axes[1].plot(st, [x.get("eval/episode_cost", np.nan) for x in e], **kw)
    axes[0].set_ylabel("Eval speed (m/s)")
    axes[1].set_ylabel("Eval episode cost")
    axes[1].axhline(BUDGET, ls="--", color="k", lw=0.8)
    axes[1].set_yscale("symlog", linthresh=1.0)
    axes[1].set_ylim(bottom=0)
    for a in axes:
        a.set_xlabel("Environment steps (M)")
        a.grid(alpha=0.3)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"single_body_curves.{ext}", dpi=200)
    plt.close(fig)


def gene_table(evals, out):
    lines = ["| Run | " + " | ".join(GENES) + " | Mass (kg) |", "|---|" + "---|" * (len(GENES) + 1)]
    for prefix, _ in CONDITIONS:
        if not prefix.startswith("cd_"):
            continue
        for r in runs_of(prefix, evals):
            m = re.search(r"mode \[([^\]]*)\]", evals[r]["body"])
            if not m:
                continue
            mode = np.array([float(x) for x in m.group(1).split()])
            scale = 1.0 + 0.4 * np.clip(mode, -1, 1)
            lines.append(f"| {r} | " + " | ".join(f"{s:.2f}" for s in scale) + f" | {evals[r].get('mass_kg', float('nan')):.1f} |")
    (out / "evolved_bodies.md").write_text("Scale factors on the standard Safety Gym ant (1.00 = standard; box 0.6-1.4).\n\n"
                                           + "\n".join(lines) + "\n")


def bench_records(root):
    """Every *.jsonl under <root>/bench: the GPU rows come from the cluster
    (results.jsonl), the Safety-Gymnasium CPU rows from the laptop."""
    return [json.loads(l) for p in sorted((root / "bench").glob("*.jsonl"))
            for l in p.read_text().splitlines() if l.strip()]


def bench(root, out):
    recs = bench_records(root)
    if not recs:
        return
    ok = [r for r in recs if "steps_per_s" in r]
    lines = ["| System | Task | Variant | Envs | Env steps/s | Physics steps/s | Physics (dt x substeps, solver) |",
             "|---|---|---|---|---|---|---|"]
    best = {}
    for r in ok:
        key = (r["system"], r["impl"], r["task"], r["variant"])
        if key not in best or r["steps_per_s"] > best[key]["steps_per_s"]:
            best[key] = r
    for key in sorted(best, key=lambda k: (k[2], -best[k]["steps_per_s"])):
        r = best[key]
        sysname = r["system"] + ("" if r["impl"] in ("cpu",) else f" ({'MuJoCo Warp' if r['impl'] == 'warp' else 'MJX-JAX'})")
        lines.append(f"| {sysname} | {r['task']} | {r['variant']} | {r['n']} | {r['steps_per_s']:,.0f} | "
                     f"{r.get('physics_steps_per_s', float('nan')):,.0f} | {r.get('physics_dt')} x {r.get('substeps')}, {r.get('solver')} |")
    errs = [r for r in recs if "error" in r]
    (out / "bench_table.md").write_text(
        "Best throughput per configuration (random actions). One env step = 0.02 s simulated in every row "
        "except Safety-Gymnasium 'native' ant (0.1 s).\n\n" + "\n".join(lines) + "\n"
        + ("\nFailed configurations:\n" + "\n".join(f"- {r['system']} {r['task']} {r['variant']} n={r.get('n')}: {r['error'][:120]}" for r in errs) if errs else ""))
    print("\n".join(lines))
    for task in ("pointgoal2", "antgoal2", "minefield"):
        rows = [r for r in ok if r["task"] == task]
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        groups = {}
        for r in rows:
            groups.setdefault((r["system"], r["impl"], r["variant"]), []).append(r)
        for (sysn, impl, var), rs in sorted(groups.items()):
            rs = sorted(rs, key=lambda x: x["n"])
            lab = f"{sysn} [{'Warp' if impl == 'warp' else 'MJX-JAX' if impl == 'jax' else 'CPU'}] {var}"
            if impl == "cpu":
                for x in rs:
                    ax.scatter([x["n"]], [x["steps_per_s"]], marker="s", s=30, label=f"{lab} ({x['n']} procs)")
            else:
                ax.plot([x["n"] for x in rs], [x["steps_per_s"] for x in rs], marker="o", ms=3, label=lab)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Parallel environments")
        ax.set_ylabel("Environment steps / s")
        ax.set_title(task, fontsize=9)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=5.5, frameon=False, loc="lower right")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"bench_{task}.{ext}", dpi=200)
        plt.close(fig)


def throughput_table(root, tdir):
    """Paper Table tab:throughput: PointGoal2, matched physics, steps/s at every
    batch size both GPU systems were measured at, so the comparison does not
    rest on each system's best size alone (user, 2026-10-27). Safety-Gymnasium =
    its best process count (vector mode), one number across the batch columns;
    mjx-safety-gym = the patched variant (its shipped debug print removed)."""
    recs = bench_records(root)
    if not recs:
        return
    ok = [r for r in recs if "steps_per_s" in r and r["task"] == "pointgoal2"]
    is_mjxsg = lambda r: r["system"].startswith("mjx-safety-gym") and r["variant"] == "patched"
    is_ours = lambda r: r["system"] == "morphosafety" and r["impl"] == "warp"
    sg = [r for r in ok if r["system"].startswith("safety-gymnasium") and r.get("physics") == "matched"
          and r.get("mode") == "vector"]
    sg = max(sg, key=lambda r: r["steps_per_s"]) if sg else None
    # Batch sizes measured for BOTH GPU systems (an OOM leaves no steps_per_s).
    sizes = sorted({r["n"] for r in ok if is_mjxsg(r)} & {r["n"] for r in ok if is_ours(r)})

    def at(pred, n):
        rs = [r for r in ok if pred(r) and r["n"] == n]
        return max(rs, key=lambda r: r["steps_per_s"])["steps_per_s"] if rs else None

    def num(x):
        return "\\TODO{}" if x is None else f"{x:,.0f}".replace(",", "{,}")

    cols = len(sizes)
    lines = [f"\\begin{{tabular}}{{ll{'r' * cols}}}", "\\toprule",
             f" & & \\multicolumn{{{cols}}}{{c}}{{Batch size (environments)}} \\\\",
             f"\\cmidrule(l){{3-{2 + cols}}}",
             "Simulator & Physics & " + " & ".join(f"{n:,}".replace(",", "{,}") for n in sizes) + " \\\\",
             "\\midrule",
             "Safety-Gymnasium~\\cite{ji2023safetygymnasium} & MuJoCo (CPU) & "
             + (f"\\multicolumn{{{cols}}}{{c}}{{{num(sg['steps_per_s'])} ({sg['n']} processes)}}" if sg
                else " & ".join(["\\TODO{}"] * cols)) + " \\\\"]
    best = {}
    for name, phys, pred in [("mjx-safety-gym~\\cite{as2025spidrsimpleapproachzeroshot}", "MJX-JAX", is_mjxsg),
                             ("Ours", "MuJoCo Warp", is_ours)]:
        vals = [at(pred, n) for n in sizes]
        best[phys] = max((v for v in vals if v), default=None)
        cells = [num(v) if v != best[phys] else f"\\textbf{{{num(v)}}}" for v in vals]
        lines.append(f"{name} & {phys} & " + " & ".join(cells) + " \\\\")
    ratio = [(at(is_ours, n), at(is_mjxsg, n)) for n in sizes]
    lines += ["\\midrule",
              "\\multicolumn{2}{l}{Ours / mjx-safety-gym} & "
              + " & ".join(f"{a / b:.1f}$\\times$" if a and b else "--" for a, b in ratio) + " \\\\",
              "\\bottomrule", "\\end{tabular}"]
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "throughput.tex").write_text("\n".join(lines) + "\n")
    if sg and best.get("MuJoCo Warp") and best.get("MJX-JAX"):
        print(f"throughput, best vs best: ours / mjx-safety-gym {best['MuJoCo Warp'] / best['MJX-JAX']:.1f}x, "
              f"ours / Safety-Gymnasium {best['MuJoCo Warp'] / sg['steps_per_s']:.0f}x")


PAPER_GROUPS = [  # (heading or None, [(prefix, label)])
    (None, [("nom", "Standard ant, PPO-Lagrangian")]),
    ("Co-design (2B steps)", [("cd_speed", "Speed ranking"), ("cd_ff", "Feasibility-first ranking"),
                              ("cd_unc", "No constraint")]),
    ("Evolved body, retrained from scratch with PPO-Lagrangian (300M steps)",
     [("fx_cd_speed", "From speed ranking"), ("fx_cd_ff", "From feasibility-first ranking"),
      ("fx_cd_unc", "From unconstrained co-design")]),
]


def paper_tables(evals, tdir):
    """LaTeX tables for the paper, generated from the eval JSONs (no retyping)."""
    tdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for head, items in PAPER_GROUPS:
        if head:
            rows.append(r"\midrule" + "\n" + rf"\multicolumn{{9}}{{l}}{{\emph{{{head}}}}} \\")
        for prefix, label in items:
            rs = runs_of(prefix, evals)
            if not rs:
                continue
            cells = []
            for key, _, scale, dec in METRICS:
                m, se = mean_se([evals[r]["pooled"][key]["mean"] * scale for r in rs])
                cells.append(f"{m:.{dec}f}" + (rf"\,$\pm$\,{se:.{dec}f}" if not np.isnan(se) else ""))
            rows.append(("\\quad " if head else "") + label + " & " + " & ".join(cells) + r" \\")
    head = ("Condition & Return & Speed (m/s) & Cost & Hazard steps & Flipped (\\%) & OOB (\\%) "
            "& Hazard-free (\\%) & Within budget (\\%) \\\\")
    (tdir / "main_results.tex").write_text(
        "\\begin{tabular}{lcccccccc}\n\\toprule\n" + head + "\n\\midrule\n" + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n")
    brow = []
    for prefix, label in (("cd_speed", "Speed ranking"), ("cd_ff", "Feasibility first"), ("cd_unc", "No constraint")):
        for r in runs_of(prefix, evals):
            m = re.search(r"mode \[([^\]]*)\]", evals[r]["body"])
            if not m:
                continue
            sc = 1.0 + 0.4 * np.clip(np.array([float(x) for x in m.group(1).split()]), -1, 1)
            brow.append(f"{label}, seed {r[-1]} & " + " & ".join(f"{v:.2f}" for v in sc)
                        + f" & {evals[r]['mass_kg']:.1f}" + r" \\")
    (tdir / "evolved_bodies.tex").write_text(
        "\\begin{tabular}{lcccccccc}\n\\toprule\n"
        "& \\multicolumn{3}{c}{Length} & \\multicolumn{3}{c}{Radius} & Torso & Mass \\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
        "Run & hip & thigh & shin & hip & thigh & shin & radius & (kg) \\\\\n\\midrule\n"
        "Standard ant & 1.00 & 1.00 & 1.00 & 1.00 & 1.00 & 1.00 & 1.00 & 42.3 \\\\\n\\midrule\n"
        + "\n".join(brow) + "\n\\bottomrule\n\\end{tabular}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path("logs/vast"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("paper/results"))
    ap.add_argument("--paper_dir", type=pathlib.Path, default=None,
                    help="also write paper tables to <dir>/tables and copy figure PDFs to <dir>/figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    evals = {p.stem: json.loads(p.read_text()) for p in sorted((args.root / "eval").glob("*.json"))}
    logs = {p.stem: parse_log(p) for p in sorted((args.root / "queue").glob("*.log"))
            if not p.stem.startswith(("eval_", "bench", "smoke"))}
    if evals:
        main_table(evals, args.out)
        per_run_table(evals, args.out)
        gene_table(evals, args.out)
        scatter(evals, args.out)
    if logs:
        design_curves(logs, args.out)
        gene_trajectories(logs, args.out)
        single_body_curves(logs, args.out)
    bench(args.root, args.out)
    physics_agreement_figure(args.root, args.out)
    if args.paper_dir is not None:
        throughput_table(args.root, args.paper_dir / "tables")
    if args.paper_dir is not None and evals:
        import shutil

        paper_tables(evals, args.paper_dir / "tables")
        (args.paper_dir / "figures").mkdir(parents=True, exist_ok=True)
        for f in args.out.glob("*.pdf"):
            shutil.copy(f, args.paper_dir / "figures" / f.name)
    print(f"wrote {sorted(p.name for p in args.out.iterdir())}")


if __name__ == "__main__":
    main()
