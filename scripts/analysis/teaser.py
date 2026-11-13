"""The paper's headline figure: two ants at the same moment, side by side.

    python scripts/analysis/teaser.py pick renders/teaser/lattice_evo_s0 --mode over
    python scripts/analysis/teaser.py pick renders/teaser/random_ff_s0_seed0 --mode between
    python scripts/analysis/teaser.py pair renders/teaser/lattice_evo renders/teaser/lattice_std --mode over
    python scripts/analysis/teaser.py compose LEFT.png RIGHT.png --labels "Standard ant" \
        "Evolved ant" --times 3.1 2.4 --out paper/gecco_draft/figures/teaser_lattice.png

`pick` reads the per-frame foot and hazard positions that scripts/export_usd.py
writes and lists the frames of ONE rollout that show what the figure is about:
  over     a raised foot directly above a hazard disc while nothing is touched,
           i.e. the ant stepping over a hazard rather than around it
  between  hazards close on both sides of the torso while nothing is touched,
           i.e. the ant threading between them
`pair` matches an evolved rollout with a standard one AT THE SAME DISTANCE along
the corridor (the user's spec, 2026-10-25):
  over     a hazard the evolved ant walks over (body above it, a foot raised over
           it) while the standard ant, at that hazard, passes it to the side
  between  a tight gap the evolved ant threads while the standard ant, at the
           same distance, is outside that gap (a different route)
and prints the frames to render plus the shared camera position (--pin).
`compose` puts two renders (scripts/render_cycles.py --still) side by side,
each under a dark bar with its label and its own elapsed time, like the
earlier evolved-vs-standard comparison video.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

GROUND_EPS = 0.02  # m: a foot higher than this is in the air (the cost's grounding test)


def load(run: pathlib.Path) -> dict:
    meta = json.loads((run / "hazard_contacts.json").read_text())
    meta["feet"] = np.asarray(meta["track"]["feet"])      # (F, 4, 3) lowest point of each lower leg
    meta["torso"] = np.asarray(meta["track"]["torso"])    # (F, 3)
    meta["haz"] = np.asarray(meta["hazards"])             # (H, 2)
    meta["touch"] = np.asarray(meta["hazard_contacts"])   # (F, H)
    return meta


def over_scores(m: dict) -> list[tuple]:
    """(score, frame, foot, hazard, distance, height): feet in the air above a disc."""
    out = []
    for f, feet in enumerate(m["feet"]):
        if m["touch"][f].any():
            continue
        for k, (x, y, z) in enumerate(feet):
            if z <= GROUND_EPS:
                continue
            dist = np.hypot(m["haz"][:, 0] - x, m["haz"][:, 1] - y)
            h = int(dist.argmin())
            if dist[h] < m["hazard_radius"]:
                # Nearer the centre and higher reads as "over it" in a still.
                score = (1 - dist[h] / m["hazard_radius"]) * min(z, 0.12)
                out.append((score, f, k, h, float(dist[h]), float(z)))
    return sorted(out, reverse=True)


def gap_of(m: dict, i: int, j: int, xy) -> tuple[float, float]:
    """Where `xy` sits relative to the gap between hazards i and j: (t, d), the
    position along the line joining their centres (0 at i, 1 at j) and the
    distance from that line."""
    a, b = m["haz"][i], m["haz"][j]
    ab = b - a
    t = float(np.dot(np.asarray(xy) - a, ab) / np.dot(ab, ab))
    d = float(np.linalg.norm(np.asarray(xy) - (a + t * ab)))
    return t, d


def between_scores(m: dict, reach: float = 0.6, min_gap: float = 0.15) -> list[tuple]:
    """(score, frame, edge gap, i, j): the torso crossing the line between two
    hazards (well inside the segment, within 6 cm of it), nothing touched. The
    edge gap is the free floor between the two discs; smaller is tighter, but
    below `min_gap` the ant straddles two nearly touching discs instead of
    visibly walking between them, which a still reads as standing on them."""
    out, R = [], m["hazard_radius"]
    for f, (x, y, _) in enumerate(m["torso"]):
        if m["touch"][f].any():
            continue
        near = np.flatnonzero(np.hypot(m["haz"][:, 0] - x, m["haz"][:, 1] - y) < reach)
        best = None
        for a in range(len(near)):
            for b in range(a + 1, len(near)):
                i, j = int(near[a]), int(near[b])
                t, d = gap_of(m, i, j, (x, y))
                gap = float(np.linalg.norm(m["haz"][i] - m["haz"][j])) - 2 * R
                if 0.25 < t < 0.75 and d < 0.06 and gap > min_gap and (best is None or gap < best[2]):
                    best = (-gap, f, gap, i, j)
        if best:
            out.append(best)
    return sorted(out, reverse=True)


def first_frame_at(m: dict, x: float) -> int | None:
    """First frame at which the torso has reached x along the corridor."""
    idx = np.flatnonzero(m["torso"][:, 0] >= x)
    return int(idx[0]) if idx.size else None


def clear_of_hazards(m: dict, f: int, foot_margin: float = 0.03, body_margin: float = 0.10) -> bool:
    """At frame f, no foot is over or near any disc and the torso is clear of
    all of them: the ant reads as walking AROUND hazards, not over one."""
    R, haz = m["hazard_radius"], m["haz"]
    feet = np.asarray(m["feet"][f])[:, :2]
    d_feet = np.hypot(feet[:, None, 0] - haz[None, :, 0], feet[:, None, 1] - haz[None, :, 1])
    d_body = np.hypot(haz[:, 0] - m["torso"][f][0], haz[:, 1] - m["torso"][f][1])
    return bool(d_feet.min() >= R + foot_margin and d_body.min() >= R + body_margin)


def pair_over(evo: dict, std: dict, over_miss: float = 0.12) -> list[tuple]:
    """(score, hazard, evolved frame, standard frame, evolved miss, standard miss).

    A miss is the torso's sideways distance from a hazard's centre when the
    torso reaches that hazard's x. Over: the evolved ant's miss is at most
    `over_miss`, so the disc passes right beneath its body, between its legs,
    and it does not touch that hazard within half a second either side; the
    frame shown is that moment. Around: the standard ant, at the same point,
    passes 0.3-0.7 m to the side (still in view) without touching it either,
    and in the frame shown has no foot over any disc (clear_of_hazards): an
    earlier version checked only hazard h, and the draft showed the standard
    ant with a leg over the neighbouring disc."""
    half = round(0.5 * std["fps"])
    out = []
    for h, (hx, hy) in enumerate(evo["haz"]):
        fe, fs_h = first_frame_at(evo, hx), first_frame_at(std, hx)
        if fe is None or fs_h is None:
            continue
        fs = first_frame_at(std, evo["torso"][fe][0])
        miss_e = abs(evo["torso"][fe][1] - hy)
        miss_s = abs(std["torso"][fs_h][1] - hy)
        if (miss_e > over_miss or not 0.3 <= miss_s <= 0.7
                or evo["touch"][max(0, fe - half):fe + half + 1, h].any()
                or std["touch"][max(0, fs_h - half):fs_h + half + 1, h].any()
                or not clear_of_hazards(std, fs)):
            continue
        out.append((miss_s - miss_e, h, fe, fs, float(miss_e), float(miss_s)))
    return sorted(out, reverse=True)


def pair_between(evo: dict, std: dict) -> list[tuple]:
    """(score, evolved frame, standard frame, gap, i, j, standard t): the evolved
    ant threading the gap between hazards i and j while the standard ant, at the
    same distance, is beside the pair rather than in it (t outside 0..1)."""
    out = []
    for _, f, gap, i, j in between_scores(evo):
        fs = first_frame_at(std, evo["torso"][f][0])
        if fs is None or std["touch"][fs].any():
            continue
        t, _ = gap_of(std, i, j, std["torso"][fs][:2])
        outside = max(-t, t - 1.0)  # in units of the pair's spacing
        if outside > 0.15:
            out.append((outside / gap, f, fs, gap, i, j, t))
    return sorted(out, reverse=True)


def pair(args) -> None:
    evo, std = load(args.evolved), load(args.standard)
    if not np.allclose(evo["haz"], std["haz"]):
        raise SystemExit("the two rollouts have different hazard layouts: export them with the same --seed")
    fps = evo["fps"]
    rows = pair_over(evo, std) if args.mode == "over" else pair_between(evo, std)
    print(f"{args.evolved.name} vs {args.standard.name}: {len(rows)} candidates")
    shown = set()
    for r in rows:
        if args.mode == "over":
            _, h, fe, fs, miss_e, miss_s = r
            what = f"hazard {h}: evolved torso {100 * miss_e:.0f} cm from its centre, standard {100 * miss_s:.0f} cm"
        else:
            _, fe, fs, gap, i, j, t = r
            what = (f"gap of {100 * gap:.0f} cm between hazards {i} and {j}; "
                    f"standard ant beside the pair (t = {t:+.2f}, inside would be 0..1)")
        key = round(evo["torso"][fe][0], 1)
        if key in shown:
            continue
        shown.add(key)
        x = evo["torso"][fe][0]
        pin_y = (evo["torso"][fe][1] + std["torso"][fs][1]) / 2  # camera between the two ants
        print(f"  x {x:+.2f}: evolved frame {fe} ({fe / fps:.2f} s), standard frame {fs} ({fs / fps:.2f} s); "
              f"{what}  ->  --pin {x:.2f} {pin_y:.2f}")
        if len(shown) >= args.top:
            break


def search(args) -> None:
    """Best `pair` over many rollouts: <dir>/seed<N>/ from export_usd.py --track_only --seeds.
    Random fields pair the same seed only (same layout); on the lattice every
    seed has the same layout, so any evolved rollout can meet any standard one.
    Both episodes must end at the finish line: a standard ant that flips or
    leaves the corridor is not the comparison the figure claims."""
    def runs(d):
        return {p.name: p for p in sorted(d.iterdir()) if (p / "hazard_contacts.json").is_file()}
    evo_runs, std_runs = runs(args.evolved), runs(args.standard)
    stds = {k: load(v) for k, v in std_runs.items()}
    found = []
    for en, ep in evo_runs.items():
        evo = load(ep)
        if evo["outcome"] != "arrived":
            continue
        for sn, std in stds.items():
            if std["outcome"] != "arrived" or not np.allclose(evo["haz"], std["haz"]):
                continue
            rows = pair_over(evo, std) if args.mode == "over" else pair_between(evo, std)
            for r in rows[:2]:
                found.append((r[0], en, sn, r, evo["fps"], evo, std))
    found.sort(key=lambda f: f[0], reverse=True)
    print(f"{len(found)} candidates over {len(evo_runs)} evolved x {len(stds)} standard rollouts")
    best = None
    for score, en, sn, r, fps, evo, std in found[:args.top]:
        fe, fs = (r[2], r[3]) if args.mode == "over" else (r[1], r[2])
        # One camera for both panels, centred between the two ants so both stay in view.
        pin_y = float((evo["torso"][fe][1] + std["torso"][fs][1]) / 2)
        if args.mode == "over":
            what = f"hazard {r[1]}, standard ant {100 * r[5]:.0f} cm beside it"
        else:
            what = f"{100 * r[3]:.0f} cm gap between hazards {r[4]} and {r[5]}, standard ant outside it"
        line = dict(evolved=en, standard=sn, evolved_frame=int(fe), standard_frame=int(fs),
                    evolved_time=round(fe / fps, 2), standard_time=round(fs / fps, 2),
                    pin=[round(float(evo["torso"][fe][0]), 2), round(pin_y, 2)], score=round(float(score), 3))
        best = best or line
        print(f"  {score:6.3f}  {en} vs {sn}: frames {fe}/{fs} ({fe / fps:.2f} s / {fs / fps:.2f} s), {what}")
    if args.json and best:
        args.json.write_text(json.dumps(best))
        print(f"best -> {args.json}")


def pick(args) -> None:
    m = load(args.run)
    fps = m["fps"]
    rows = over_scores(m) if args.mode == "over" else between_scores(m)
    print(f"{args.run.name}: {m['frames']} frames at {fps:.0f} fps, {m['outcome']}, dx {m['dx']:+.2f} m")
    seen = set()
    for r in rows:
        f = r[1]
        if any(abs(f - s) < fps * 0.3 for s in seen):  # one candidate per ~0.3 s
            continue
        seen.add(f)
        detail = (f"foot {r[2]} over hazard {r[3]}: {100 * r[4]:.0f} cm from its centre, {100 * r[5]:.0f} cm up"
                  if args.mode == "over" else f"through a {100 * r[2]:.0f} cm gap between hazards {r[3]} and {r[4]}")
        print(f"  frame {f:4d}  t {f / fps:5.2f} s  torso x {m['torso'][f][0]:+.2f}  {detail}")
        if len(seen) >= args.top:
            break


def compose(args) -> None:
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib

    font_dir = pathlib.Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    panels = [Image.open(p).convert("RGB") for p in args.images]
    top, bottom = args.crop  # keep this vertical band (fractions of the height)
    panels = [p.crop((0, round(top * p.height), p.width, round(bottom * p.height))) for p in panels]
    w = args.width // 2
    h = round(w * panels[0].height / panels[0].width)
    panels = [p.resize((w, h), Image.LANCZOS) for p in panels]
    bar = round(0.09 * h)
    out = Image.new("RGB", (2 * w, h + bar), (22, 22, 28))
    big = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), round(0.55 * bar))
    small = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), round(0.45 * bar))
    draw = ImageDraw.Draw(out)
    for i, (p, label, t) in enumerate(zip(panels, args.labels, args.times)):
        clock = f"{t:.1f} s"
        x0 = i * w
        out.paste(p, (x0, bar))
        pad = round(0.35 * bar)
        draw.text((x0 + pad, bar / 2), label, font=big, fill=(240, 240, 240), anchor="lm")
        draw.text((x0 + w - pad, bar / 2), clock, font=small, fill=(240, 240, 240), anchor="rm")
    if args.divider:
        draw.rectangle([w - 1, 0, w, h + bar], fill=(22, 22, 28))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.save(args.out)
    print(f"wrote {args.out} ({out.width}x{out.height})")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("pair")
    q.add_argument("evolved", type=pathlib.Path)
    q.add_argument("standard", type=pathlib.Path)
    q.add_argument("--mode", choices=["over", "between"], required=True)
    q.add_argument("--top", type=int, default=8)
    r = sub.add_parser("search")
    r.add_argument("evolved", type=pathlib.Path, help="dir of seed<N>/ rollouts")
    r.add_argument("standard", type=pathlib.Path, help="dir of seed<N>/ rollouts")
    r.add_argument("--mode", choices=["over", "between"], required=True)
    r.add_argument("--top", type=int, default=10)
    r.add_argument("--json", type=pathlib.Path, default=None, help="write the best match here")
    p = sub.add_parser("pick")
    p.add_argument("run", type=pathlib.Path)
    p.add_argument("--mode", choices=["over", "between"], required=True)
    p.add_argument("--top", type=int, default=8)
    c = sub.add_parser("compose")
    c.add_argument("images", type=pathlib.Path, nargs=2, help="left, right")
    c.add_argument("--labels", nargs=2, required=True)
    c.add_argument("--times", type=float, nargs=2, required=True, help="elapsed seconds shown on each panel")
    c.add_argument("--width", type=int, default=2400, help="output width in pixels")
    c.add_argument("--divider", action=argparse.BooleanOptionalAction, default=True)
    c.add_argument("--crop", type=float, nargs=2, default=(0.0, 1.0), metavar=("TOP", "BOTTOM"),
                   help="keep rows from TOP to BOTTOM, as fractions of the render's height")
    c.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    {"pick": pick, "pair": pair, "search": search, "compose": compose}[args.cmd](args)


if __name__ == "__main__":
    main()
