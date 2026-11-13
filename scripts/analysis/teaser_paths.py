"""The paper's headline figure (2026-10-27): the standard ant and evolved ants
crossing the SAME random hazard field, seen from straight above, one strip
per ant, each with the dotted path its torso took and a red cross wherever a
foot entered a hazard. Replaces the same-distance close-ups of teaser.py,
which the supervisor found did not say much at a glance.

    python scripts/analysis/teaser_paths.py search renders/teaser/paths/search_nom_s0 \\
        renders/teaser/paths/search_cd_speed_s2 renders/teaser/paths/search_cd_ff_s1 \\
        --json renders/teaser/paths/best.json
    python scripts/analysis/teaser_paths.py compose renders/teaser/paths/nom_s0 \\
        renders/teaser/paths/cd_speed_s2 renders/teaser/paths/cd_ff_s1 \\
        --region -5.7 6.7 -1.05 1.05 --out paper/gecco_draft/figures/teaser_paths.png

Both read what scripts/export_usd.py writes (hazard_contacts.json: per frame,
the torso, each foot's lowest point, and which hazards are charged); the first
directory is the standard ant. `search` picks a REPRESENTATIVE layout, not the
most flattering one (user, 2026-10-27): of the layouts every ant crossed, the
one where each ant's number of hazard entries is closest to its own mean over
all of them. `compose` draws the paths over top-down stills from
scripts/render_cycles.py --overview.

A hazard ENTRY is the first frame of a run of frames in which a hazard is
charged; its cross sits on the grounded foot nearest that hazard's centre.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

import numpy as np

GROUND_EPS = 0.02  # m: the cost's grounding test (training's ground_contact_eps)
ENTRY = "#d03b3b"  # status red
# The paper's palette (overnight_report.COLORS), by run-name prefix.
PALETTE = {"nom": ("#52514e", "Standard ant"), "cd_speed": ("#2a78d6", "Evolved ant, speed ranking"),
           "cd_ff": ("#eb6834", "Evolved ant, feasibility first"), "cd_unc": ("#1baf7a", "Evolved ant, no constraint")}


def style_of(run: pathlib.Path) -> tuple[str, str]:
    name = re.sub(r"^search\d*_", "", run.name)
    return PALETTE[name.rsplit("_s", 1)[0]]


def load(run: pathlib.Path) -> dict:
    m = json.loads((run / "hazard_contacts.json").read_text())
    m["torso"] = np.asarray(m["track"]["torso"])           # (F, 3)
    m["feet"] = np.asarray(m["track"]["feet"])             # (F, 4, 3)
    m["haz"] = np.asarray(m["hazards"])                    # (H, 2)
    m["touch"] = np.asarray(m["hazard_contacts"], bool)    # (F, H)
    return m


def entries(m: dict) -> list[tuple[int, int, np.ndarray]]:
    """(frame, hazard, xy of the foot that entered) for every hazard entry."""
    out = []
    t = m["touch"]
    start = t & ~np.vstack([np.zeros((1, t.shape[1]), bool), t[:-1]])
    for f, h in zip(*np.nonzero(start)):
        feet = m["feet"][f]
        d = np.hypot(feet[:, 0] - m["haz"][h, 0], feet[:, 1] - m["haz"][h, 1])
        d = np.where(feet[:, 2] <= GROUND_EPS, d, np.inf)
        xy = feet[int(d.argmin()), :2] if np.isfinite(d.min()) else m["haz"][h]
        out.append((int(f), int(h), xy))
    return out


def gaps_threaded(m: dict, max_gap: float = 0.4) -> int:
    """How many times the torso passes between two hazards less than `max_gap`
    apart edge to edge: crossing the segment joining their centres."""
    xy, haz, r = m["torso"][:, :2], m["haz"], m["hazard_radius"]
    n = 0
    for i in range(len(haz)):
        for j in range(i + 1, len(haz)):
            a, b = haz[i], haz[j]
            if np.hypot(*(b - a)) - 2 * r > max_gap:
                continue
            # Sign of the torso's side of the line a-b, where its projection falls between them.
            ab = b - a
            t = ((xy - a) @ ab) / (ab @ ab)
            side = np.sign((xy[:, 0] - a[0]) * ab[1] - (xy[:, 1] - a[1]) * ab[0])
            between = (t > 0) & (t < 1)
            flips = (side[1:] != side[:-1]) & between[1:] & between[:-1]
            n += int(flips.any())
    return n


def crosses_between(m: dict, a: np.ndarray, b: np.ndarray) -> bool:
    """Does the torso pass between hazard centres a and b (cross the segment ab)?"""
    xy, ab = m["torso"][:, :2], b - a
    t = ((xy - a) @ ab) / (ab @ ab)
    side = np.sign((xy[:, 0] - a[0]) * ab[1] - (xy[:, 1] - a[1]) * ab[0])
    between = (t > 0) & (t < 1)
    return bool(((side[1:] != side[:-1]) & between[1:] & between[:-1]).any())


def gap_contrasts(threader: dict, other: dict, max_gap: float = 0.4) -> list[tuple[int, int]]:
    """Tight gaps (hazard pairs less than `max_gap` apart edge to edge) that
    `threader` passes through without touching either hazard, while `other`
    enters one of the two: the figure's 'threads a gap the standard ant steps
    into' (user, 2026-10-27)."""
    haz, r = threader["haz"], threader["hazard_radius"]
    hit_t = {h for _, h, _ in entries(threader)}
    hit_o = {h for _, h, _ in entries(other)}
    out = []
    for i in range(len(haz)):
        for j in range(i + 1, len(haz)):
            if np.hypot(*(haz[j] - haz[i])) - 2 * r > max_gap or {i, j} & hit_t or not {i, j} & hit_o:
                continue
            if crosses_between(threader, haz[i], haz[j]):
                out.append((i, j))
    return out


def summary(m: dict) -> dict:
    return {"outcome": m["outcome"], "seconds": float(m["seconds"]), "entries": len(entries(m)),
            "contact_s": float(m["touch"].any(1).sum() / m["fps"]), "gaps": gaps_threaded(m)}


def search(args) -> None:
    names = [re.sub(r"^search\d*_", "", d.name) for d in args.runs]
    rows = []
    for s_dir in sorted(args.runs[0].glob("seed*"), key=lambda p: int(p.name[4:])):
        dirs = [r / s_dir.name for r in args.runs]
        if not all((d / "hazard_contacts.json").exists() for d in dirs):
            continue
        ms = [load(d) for d in dirs]
        if any(not np.allclose(m["haz"], ms[0]["haz"]) for m in ms):
            raise SystemExit(f"{s_dir.name}: the rollouts saw different hazard fields")
        ss = [summary(m) for m in ms]
        if all(s["outcome"] == "arrived" for s in ss):
            # The gap the threader (feasibility first, if present) passes and the standard ant enters.
            ti = next((i for i, n in enumerate(names) if n.startswith("cd_ff")), None)
            gaps = gap_contrasts(ms[ti], ms[0]) if ti is not None else []
            rows.append({"seed": int(s_dir.name[4:]), "gap_contrasts": gaps, **dict(zip(names, ss))})
    e = np.array([[r[n]["entries"] for n in names] for r in rows], float)
    mean, sd = e.mean(0), e.std(0) + 1e-9
    for r, ei in zip(rows, e):
        r["typicality"] = float(np.sum(((ei - mean) / sd) ** 2))  # 0 = every ant exactly at its mean
    rows.sort(key=lambda r: r["typicality"])
    print(f"{len(rows)} layouts every ant crossed. Mean hazard entries per crossing: "
          + ", ".join(f"{n} {m:.1f} (sd {s:.1f})" for n, m, s in zip(names, mean, sd)))
    # Only layouts that show the threading contrast, when there is a threader.
    shown = [r for r in rows if r["gap_contrasts"]] if any(r["gap_contrasts"] for r in rows) else rows
    print(f"{len(shown)} of them have a tight gap the threader passes and the standard ant enters; most typical:")
    print(" seed | " + " | ".join(f"{n}: s, entries" for n in names) + " | contrast gaps | typicality")
    for r in shown[:args.top]:
        print(f" {r['seed']:4d} | " + " | ".join(
            f"{r[n]['seconds']:5.1f} {r[n]['entries']:3d}" for n in names)
              + f" | {len(r['gap_contrasts'])} | {r['typicality']:.2f}")
    if args.json and shown:
        best = dict(shown[0], mean_entries=dict(zip(names, mean.tolist())), layouts=len(rows))
        args.json.write_text(json.dumps(best, indent=1))
        print("wrote", args.json)


def path_dots(m: dict, spacing: float, clear: float) -> np.ndarray:
    """Torso xy resampled every `spacing` m of path, minus the stretch under
    the robot's final pose (within `clear` m of its torso), where dots would
    be drawn over its body."""
    xy = m["torso"][:, :2]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    at = np.arange(0.0, s[-1], spacing)
    dots = np.stack([np.interp(at, s, xy[:, 0]), np.interp(at, s, xy[:, 1])], 1)
    return dots[np.hypot(*(dots - xy[-1]).T) > clear]


def compose(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt

    x0, x1, y0, y1 = args.region
    n = len(args.runs)
    # Each ant's name and numbers sit in a column left of its strip, and the
    # caption explains dots and crosses: no title rows and no legend row, so the
    # figure takes as little of the first page as the strips allow (user, 2026-10-27).
    col_w, gap = args.label_col, 0.06  # inches
    strip_w = args.width - col_w
    strip_h = strip_w * (y1 - y0) / (x1 - x0)
    fig_h = n * strip_h + (n - 1) * gap
    fig = plt.figure(figsize=(args.width, fig_h))
    halo = [pe.withStroke(linewidth=3.2, foreground="white")]
    for k, run in enumerate(args.runs):
        col, label = style_of(run)
        m = load(run)
        stills = sorted(run.glob("still_overview_*.png"), key=lambda p: int(p.stem.rsplit("_", 1)[-1]))
        img = plt.imread(stills[-1])
        bottom = fig_h - (k + 1) * strip_h - k * gap
        ax = fig.add_axes((col_w / args.width, bottom / fig_h, strip_w / args.width, strip_h / fig_h))
        ax.imshow(img, extent=(x0, x1, y0, y1), interpolation="lanczos")
        reach = float(np.max(np.hypot(*(m["feet"][-1][:, :2] - m["torso"][-1, :2]).T)))
        d = path_dots(m, args.spacing, clear=reach + 0.12)
        ax.plot(d[:, 0], d[:, 1], "o", ms=2.4, color=col, mec="white", mew=0.5)
        if args.highlight:
            # Ring the tight gap the threader passes and the standard ant steps into.
            from matplotlib.patches import Ellipse
            a, b = m["haz"][args.highlight[0]], m["haz"][args.highlight[1]]
            r = m["hazard_radius"]
            ang = np.degrees(np.arctan2(*(b - a)[::-1]))
            ax.add_patch(Ellipse((a + b) / 2, np.hypot(*(b - a)) + 2 * r + 0.22, 2 * r + 0.3, angle=ang,
                                 fill=False, ec="#0b0b0b", lw=0.9, ls=(0, (3, 2)), zorder=3))
            if run.name.startswith("cd_ff"):
                gap = np.hypot(*(b - a)) - 2 * r
                ax.annotate(f"{100 * gap:.0f} cm gap", ((a + b) / 2), xytext=(22, 2), textcoords="offset points",
                            ha="left", va="center", fontsize=6.5, color="#0b0b0b",
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        for _, _, xy in entries(m):
            ax.plot(*xy, marker="x", ms=6.5, mew=1.7, color=ENTRY, path_effects=halo)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.axis("off")
        s = summary(m)
        e = s["entries"]
        # "Evolved ant, speed ranking" -> name lines "Evolved ant" / "speed ranking".
        name = label.split(", ")
        lines = [(t, "bold") for t in name] + [(f"{s['seconds']:.1f} s", "normal"),
                                              (f"{e} hazard entr{'y' if e == 1 else 'ies'}", "normal")]
        top = (bottom + strip_h / 2) / fig_h + 0.5 * len(lines) * args.line / fig_h
        fig.text(0.0, top, "\u25cf", fontsize=7.5, color=col, va="top")
        for i, (text, weight) in enumerate(lines):
            fig.text(0.11 / args.width, top - i * args.line / fig_h, text, fontsize=7.5, fontweight=weight,
                     color="#0b0b0b", va="top")
        print(f"{label}: {s['seconds']:.1f} s, {e} entries, {s['gaps']} tight gaps threaded, "
              f"{len(d)} path dots, seed {m['seed']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi)
    print("wrote", args.out)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("runs", type=pathlib.Path, nargs="+", help="search_<run>/ dirs of seed<N>/ rollouts, standard first")
    s.add_argument("--top", type=int, default=12)
    s.add_argument("--json", type=pathlib.Path, default=None, help="write the chosen layout here")
    c = sub.add_parser("compose")
    c.add_argument("runs", type=pathlib.Path, nargs="+",
                   help="export_usd.py dirs named after their run, each with an overview still; one strip each")
    c.add_argument("--region", type=float, nargs=4, required=True, metavar=("X0", "X1", "Y0", "Y1"),
                   help="the world rectangle the stills show (render_cycles.py --overview)")
    c.add_argument("--spacing", type=float, default=0.12, help="metres of path between dots")
    c.add_argument("--width", type=float, default=7.0, help="inches: the paper's text width")
    c.add_argument("--label_col", type=float, default=1.08, help="inches of label column left of the strips")
    c.add_argument("--highlight", type=int, nargs=2, default=None, metavar=("I", "J"),
                   help="ring the gap between hazards I and J (search's gap_contrasts) in every strip")
    c.add_argument("--line", type=float, default=0.13, help="inches per line of label text")
    c.add_argument("--dpi", type=int, default=400)
    c.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    {"search": search, "compose": compose}[args.cmd](args)


if __name__ == "__main__":
    main()
