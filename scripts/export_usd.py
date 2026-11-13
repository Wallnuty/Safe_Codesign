"""Record a policy rollout as an animated USD scene, for path-traced rendering.

Runs the policy exactly as main.py does (same env reconstruction, action held
for action_repeat steps) and writes every `--every`-th physics step through
MuJoCo's own USD exporter. Also writes `<out>/hazard_contacts.json`: per frame,
which hazards are being charged (GoToGoal.hazard_contacts, the same test the
cost uses), so the renderer can light them up like the viewer does.

    JAX_PLATFORMS=cpu python scripts/export_usd.py \
        --checkpoint checkpoints/cluster/ant_codesign_lagrangian_b2_grid7_2000M \
        --design_from checkpoints/cluster/ant_codesign_lagrangian_b2_grid7_2000M \
        --out renders/codesign_b2

then render it with scripts/render_cycles.py (in the `blender` conda env).

Lidar rings (sites) are not exported; the recording stops at the end of the
first episode so the video never shows a reset teleport.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

import jax
import mujoco
import numpy as np
import orbax.checkpoint as ocp
from mujoco import mjx
from mujoco.usd.exporter import USDExporter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_checkpoint import build_policy  # noqa: E402

from mjx_safety_gym import backend  # noqa: E402  (library default: jax)
from mjx_safety_gym import design as design_lib  # noqa: E402
from mjx_safety_gym import morphology as morph_lib  # noqa: E402
from mjx_safety_gym.algorithms import train_ppo  # noqa: E402
from mjx_safety_gym.envs.minefield import Minefield  # noqa: E402


def evolved_spec(path: pathlib.Path) -> morph_lib.MorphologySpec:
    """The co-design mode, read the same way main.py --design_from does."""
    side = design_lib.DesignLoop.SIDECAR
    if not (path / side).is_file():
        cands = sorted(d for d in path.glob("*") if (d / side).is_file())
        if not cands:
            raise SystemExit(f"no {side} in {path} or its step dirs")
        path = cands[-1]
    z = np.load(path / side, allow_pickle=True)
    gmm = design_lib.GmmDesignDistribution(
        n_params=morph_lib.NUM_GENES, n_components=int(np.asarray(z["gmm_log_mixprobs"]).size)
    )
    gmm.load_state_dict({k[len("gmm_"):]: z[k] for k in z.files if k.startswith("gmm_")})
    print(f"evolved design from {path.name}: mode {np.round(gmm.mode(), 2)}")
    return morph_lib.MorphologySpec(gmm.to_genes(gmm.mode()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--design_from", default=None, help="co-design run/step dir: render its evolved body")
    ap.add_argument("--robot", default="ant")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="with --track_only: one rollout per seed in this process (one compile), "
                         "written to <out>/seed<N>/hazard_contacts.json")
    ap.add_argument("--seconds", type=float, default=20.0, help="max simulated seconds")
    ap.add_argument("--every", type=int, default=2, help="export every Nth physics step (2 -> 25 fps)")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--hazard_placement", choices=["lattice", "random"], default="lattice",
                    help="match the run's training layout (random: --seed picks the field)")
    ap.add_argument("--ground_contact_eps", type=float, default=0.02,
                    help="grounding tolerance of the hazard test; 0.02 m is what training charges "
                         "(the env's own default, 1 mm, lights up fewer contacts)")
    ap.add_argument("--track_only", action="store_true",
                    help="skip the USD scene: write only hazard_contacts.json (positions, contacts), "
                         "for searching many rollouts quickly with scripts/analysis/teaser.py")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ckpt = pathlib.Path(args.checkpoint).resolve()
    steps = sorted(p for p in ckpt.iterdir() if p.is_dir() and p.name.isdigit())
    leaf = steps[-1] if steps else ckpt
    want = train_ppo.checkpoint_obs_width(ocp.PyTreeCheckpointer().restore(str(leaf))[1]["policy"])
    conditioned = args.design_from is not None
    env, _, _ = train_ppo.build_env_for_checkpoint(
        lambda **k: Minefield(robot=args.robot, draw_corridor_lines=True,
                              morphology_conditioning=conditioned,
                              hazard_placement=args.hazard_placement,
                              ground_contact_eps=args.ground_contact_eps, **k),
        args.robot, want,
    )
    raw = env.unwrapped if hasattr(env, "unwrapped") else env
    if conditioned:
        spec = evolved_spec(pathlib.Path(args.design_from).resolve())
        mj = raw.build_morphology_model(spec)
        raw._mj_model = mj
        raw._mjx_model = backend.put_model(mj)
        raw._morphology_genes = jax.numpy.asarray(spec.genes, dtype=jax.numpy.float32)
        print("scales:", {k: round(v, 2) for k, v in spec.scales.items()})
    policy = build_policy(ckpt, env, deterministic=args.deterministic, seed=args.seed)
    action_repeat = train_ppo._ROBOT_DEFAULTS[args.robot]["action_repeat"]

    m = raw._mj_model
    d = mujoco.MjData(m)
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    seeds = args.seeds if args.seeds else [args.seed]
    if args.seeds and not args.track_only:
        raise SystemExit("--seeds needs --track_only: a USD scene is one rollout")
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0  # lidar rings and other debug sites stay out of the render

    reset, step = jax.jit(env.reset), jax.jit(env.step)
    contacts = jax.jit(raw.hazard_contacts)
    for seed in seeds:
        sub = out / f"seed{seed}" if args.seeds else out
        sub.mkdir(parents=True, exist_ok=True)
        # A re-export into the same dir must not leave the previous scene behind:
        # the newest file is found by its frame number below, and a stale, longer
        # or shorter scene would be rendered in place of this one.
        shutil.rmtree(sub / "usd", ignore_errors=True)
        exporter = None if args.track_only else USDExporter(
            model=m, output_directory="usd", output_directory_root=str(sub), max_geom=2000, verbose=False)
        rng = jax.random.PRNGKey(seed)
        state = reset(rng)
        site = raw._robot_site_id
        x0 = float(state.data.site_xpos[site][0])
        # Exactly the prim names the exporter writes: "<geom name>_id<geom id>_geom".
        hz_names = [f"hazard_{i}_geom_id{m.geom(f'hazard_{i}_geom').id}_geom"
                    for i in range(len(raw._hazard_body_ids))]
        # Per exported frame: torso position and each lower leg's lowest point
        # (the foot), for choosing frames to show (scripts/analysis/teaser.py).
        ankles = [m.geom(n).id for n in morph_lib._SEGMENT_GEOMS["ankle"]]
        # "cost": the episode's cost so far at each exported frame (the env's own
        # per-step cost, summed at every step whatever --every is).
        track = {"torso": [], "feet": [], "cost": []}
        frames, action, why, ep_cost = [], None, "time limit", 0.0
        n_steps = int(args.seconds / raw.sim_dt)
        for i in range(n_steps):
            if i % action_repeat == 0:
                rng, k = jax.random.split(rng)
                action, _ = policy(state.obs, k)
            state = step(state, action)
            ep_cost += float(state.info["cost"])
            if i % args.every == 0:
                mjx.get_data_into(d, m, state.data)
                mujoco.mj_forward(m, d)
                if exporter is not None:
                    exporter.update_scene(d, scene_option=opt)
                frames.append([int(v) for v in np.asarray(contacts(state.data))])
                track["torso"].append([round(float(v), 4) for v in d.xpos[m.body("robot").id]])
                feet = []
                for g in ankles:
                    axis, half, r = d.geom_xmat[g][[2, 5, 8]], m.geom_size[g][1], m.geom_size[g][0]
                    ends = [d.geom_xpos[g] + sgn * half * axis for sgn in (1.0, -1.0)]
                    low = min(ends, key=lambda e: e[2])
                    feet.append([round(float(low[0]), 4), round(float(low[1]), 4), round(float(low[2] - r), 4)])
                track["feet"].append(feet)
                track["cost"].append(round(ep_cost, 4))
            if float(state.done):
                arrived = float(raw.at_goal(state.data)) > 0
                why = "arrived" if arrived else "episode ended (flip or exit)"
                break
        # Declare metres and z-up: without these USD defaults to centimetres and
        # importers (Blender) shrink the whole scene 100x.
        usd_file = None
        if exporter is not None:
            from pxr import UsdGeom
            UsdGeom.SetStageMetersPerUnit(exporter.stage, 1.0)
            UsdGeom.SetStageUpAxis(exporter.stage, UsdGeom.Tokens.z)
            exporter.save_scene(filetype="usda")
            usd_file = max((sub / "usd" / "frames").glob("*.usda"),
                           key=lambda f: int(f.stem.rsplit("_", 1)[-1]))  # frame_125 after frame_75
        x1 = float(state.data.site_xpos[site][0])
        meta = {"usd": str(usd_file) if usd_file else None, "fps": 1.0 / (raw.sim_dt * args.every), "frames": len(frames),
                "hazard_geoms": hz_names, "hazard_contacts": frames, "outcome": why,
                "dx": x1 - x0, "seconds": len(frames) * raw.sim_dt * args.every,
                "hazards": [[round(float(v), 4) for v in np.asarray(state.data.xpos[b])[:2]]
                            for b in raw._hazard_body_ids],
                "hazard_radius": float(raw._hazard_radius), "seed": seed, "cost": ep_cost,
                "track": track}
        (sub / "hazard_contacts.json").write_text(json.dumps(meta))
        print(f"seed {seed}: {len(frames)} frames at {meta['fps']:.0f} fps ({meta['seconds']:.1f} s sim), {why}, "
              f"cost {ep_cost:.2f}, "
              f"dx {meta['dx']:+.2f} m -> {usd_file}")


if __name__ == "__main__":
    main()
