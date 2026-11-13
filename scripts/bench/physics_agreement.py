"""Physics agreement between this repo's PointGoal2 and Safety-Gymnasium's
(paper Appendix A, 2026-10-27). Runs in the mjx-warp env on a CUDA GPU, on
rollouts recorded by physics_sg_record.py in the sg env:

    python scripts/bench/physics_agreement.py --sg logs/cluster_results/report_root/bench/physics_sg_pointgoal2.npz \\
        --out logs/cluster_results/report_root/bench/physics_agreement.json

Writes the summary (JSON) and, beside it, the per-episode open-loop error
curves (.npz) that overnight_report.py plots for the paper.

Three checks against Safety-Gymnasium (MuJoCo 2.3.3, CPU, float64):
  parameters  every physical parameter of the two compiled models
  one step    each recorded state is loaded into our simulator and advanced one
              env step (two physics steps) with the recorded action; the error
              is the distance to the state Safety-Gymnasium reached
  open loop   the recorded actions replayed from each episode's first state:
              how far the two trajectories drift apart over 5 s
Ours runs as in training (MuJoCo Warp, float32, GPU) and, to separate the
MuJoCo version from the backend, on CPU MuJoCo 3 (float64) with the same model.
Each check runs twice: our model as shipped, and with Safety-Gymnasium's vase
mass. The vase mass differs because mjx-safety-gym, which this repo forks, sets
it on the vase BODY, where MuJoCo ignores it; the geom then takes the robot
XML's default density of 1, so a vase weighs 8 g instead of 8 mg.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from model_params import model_params  # noqa: E402

from mjx_safety_gym import backend  # noqa: E402
from mjx_safety_gym.envs import go_to_goal  # noqa: E402
from mjx_safety_gym.mjx_env import step as env_step  # noqa: E402

SG_VASE_MASS = 0.001 * 0.2**3  # Safety-Gymnasium: density 0.001 x a 0.2 m cube
STEP_S = 0.02  # one env step: two 0.01 s physics steps
CHUNK = 2048  # worlds per Warp call in the one-step check


def build(vase_mass):
    go_to_goal._ROBOT_CONFIGS["point"]["vase_mass"] = vase_mass
    return go_to_goal.GoToGoal(robot="point", num_hazards=10, num_vases=10, hazard_size=0.2,
                               lidar_groups=("obstacle", "goal", "object"))


def sg_states_in_our_frame(rec):
    """Safety-Gymnasium puts the agent's BODY at a random place and yaw, and
    its x/y slide joints move along the rotated body axes; our robot body sits
    at the origin, unrotated, so its joints are world x, y and heading. Vases
    are free joints, world-frame in both."""
    th = rec["body_yaw"][:, None]
    c, s = np.cos(th), np.sin(th)

    def rot(v):
        return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)

    qpos, qvel, qws = (rec[k].copy() for k in ("qpos", "qvel", "qacc_warmstart"))
    qpos[..., :2] = rec["body_xy"][:, None, :] + rot(qpos[..., :2])
    qpos[..., 2] += th
    qvel[..., :2] = rot(qvel[..., :2])
    qws[..., :2] = rot(qws[..., :2])
    return qpos, qvel, qws


def warp_one_step(env, qpos, qvel, qws, ctrl):
    backend.configure(nworld=CHUNK)
    model, mj_model = env._mjx_model, env._mj_model

    def one(q, v, w, a):
        d = backend.make_data(model, mj_model).replace(qpos=q, qvel=v, qacc_warmstart=w)
        d = env_step(model, d, a, n_substeps=2)
        return d.qpos, d.qvel

    f = jax.pmap(jax.vmap(one))  # pmap over the one device, as the trainer runs Warp
    out_q, out_v = [], []
    for i in range(0, len(qpos), CHUNK):
        n = min(CHUNK, len(qpos) - i)
        args = [np.concatenate([a[i:i + n], np.repeat(a[i + n - 1:i + n], CHUNK - n, 0)])
                for a in (qpos, qvel, qws, ctrl)]
        q, v = f(*(jnp.asarray(a, jnp.float32)[None] for a in args))
        out_q.append(np.asarray(q[0])[:n])
        out_v.append(np.asarray(v[0])[:n])
    return np.concatenate(out_q), np.concatenate(out_v)


def warp_open_loop(env, qpos0, qvel0, qws0, actions):
    backend.configure(nworld=len(qpos0))
    model, mj_model = env._mjx_model, env._mj_model

    def roll(q, v, w, acts):
        d = jax.vmap(lambda q, v, w: backend.make_data(model, mj_model).replace(
            qpos=q, qvel=v, qacc_warmstart=w))(q, v, w)

        def body(d, a):
            d = jax.vmap(lambda d, a: env_step(model, d, a, n_substeps=2))(d, a)
            return d, (d.qpos, d.qvel)

        _, (qs, vs) = jax.lax.scan(body, d, jnp.swapaxes(acts, 0, 1))
        return jnp.swapaxes(qs, 0, 1), jnp.swapaxes(vs, 0, 1)

    q, v = jax.pmap(roll)(*(jnp.asarray(a, jnp.float32)[None] for a in (qpos0, qvel0, qws0, actions)))
    return np.asarray(q[0]), np.asarray(v[0])


def cpu_one_step(mj_model, qpos, qvel, qws, ctrl):
    d = mujoco.MjData(mj_model)
    out_q, out_v = np.zeros_like(qpos), np.zeros_like(qvel)
    for i in range(len(qpos)):
        mujoco.mj_resetData(mj_model, d)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = qpos[i], qvel[i], qws[i], ctrl[i]
        mujoco.mj_step(mj_model, d, nstep=2)
        out_q[i], out_v[i] = d.qpos, d.qvel
    return out_q, out_v


def cpu_open_loop(mj_model, qpos0, qvel0, qws0, actions):
    E, T = actions.shape[:2]
    qs, vs = np.zeros((E, T, qpos0.shape[-1])), np.zeros((E, T, qvel0.shape[-1]))
    d = mujoco.MjData(mj_model)
    for e in range(E):
        mujoco.mj_resetData(mj_model, d)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = qpos0[e], qvel0[e], qws0[e]
        for t in range(T):
            d.ctrl[:] = actions[e, t]
            mujoco.mj_step(mj_model, d, nstep=2)
            qs[e, t], vs[e, t] = d.qpos, d.qvel
    return qs, vs


def errors(q, v, q_ref, v_ref):
    """Robot position (m), heading (rad) and velocity (m/s) error, and the
    largest vase position error (m)."""
    vase = np.stack([np.linalg.norm(q[..., a:a + 3] - q_ref[..., a:a + 3], axis=-1) for a in range(3, 73, 7)], -1)
    return {
        "robot_pos_m": np.linalg.norm(q[..., :2] - q_ref[..., :2], axis=-1),
        "robot_heading_rad": np.abs((q[..., 2] - q_ref[..., 2] + np.pi) % (2 * np.pi) - np.pi),
        "robot_vel_mps": np.linalg.norm(v[..., :2] - v_ref[..., :2], axis=-1),
        "vase_pos_m": vase.max(-1),
    }


def summary(x):
    x = np.asarray(x).ravel()
    return {"median": float(np.median(x)), "p99": float(np.percentile(x, 99)), "max": float(x.max()),
            "n": int(x.size)}


def compare_params(ours, sg):
    """Every parameter that differs beyond float32 rounding, as (ours, sg)."""
    diff = {}
    for k in sorted(set(ours) | set(sg)):
        a, b = ours.get(k), sg.get(k)
        if a is None or b is None:
            diff[k] = ("missing" if a is None else a.tolist(), "missing" if b is None else b.tolist())
        elif a.shape != b.shape or not np.allclose(a, b, rtol=1e-6, atol=1e-9):
            diff[k] = (a.tolist(), b.tolist())
    return diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sg", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    rec = dict(np.load(args.sg))
    sg_params = {k.split(":", 1)[1]: v for k, v in rec.items() if k.startswith("param:")}
    qpos, qvel, qws = sg_states_in_our_frame(rec)
    acts = rec["actions"]
    E, T = acts.shape[:2]
    touch, seek = rec["vase_touch"], rec["seek"]
    # SG's own motion per step, the scale the one-step errors are read against.
    scale = {"robot_step_m": summary(np.linalg.norm(qpos[:, 1:, :2] - qpos[:, :-1, :2], axis=-1)),
             "robot_speed_mps": summary(np.linalg.norm(qvel[:, 1:, :2], axis=-1))}

    backend.configure(impl="warp", njmax=512, contacts_per_world=64)  # 512 rows: see bench_morphosafety --njmax
    flat = lambda a: a[:, :-1].reshape(E * T, -1)  # states 0..T-1, the starts of the recorded steps
    q_in, v_in, w_in, a_in = flat(qpos), flat(qvel), flat(qws), acts.reshape(E * T, -1)
    q_sg1, v_sg1 = qpos[:, 1:].reshape(E * T, -1), qvel[:, 1:].reshape(E * T, -1)
    is_touch = touch.reshape(-1)
    results = {"sg_mujoco": str(rec["mujoco"]), "ours_mujoco": mujoco.__version__, "episodes": int(E),
               "steps": int(T), "touch_steps": int(is_touch.sum()), "scale": scale, "models": {}}
    all_curves = {}
    for label, vase_mass in [("shipped", None), ("sg_vase_mass", SG_VASE_MASS)]:
        env = build(vase_mass)
        res = {"param_diff": compare_params(model_params(env._mj_model), sg_params)}
        # One step from every recorded state.
        wq, wv = warp_one_step(env, q_in, v_in, w_in, a_in)
        cq, cv = cpu_one_step(env._mj_model, q_in, v_in, w_in, a_in)
        one = {}
        for pair, (q, v, qr, vr) in {"warp_vs_sg": (wq, wv, q_sg1, v_sg1), "cpu_vs_sg": (cq, cv, q_sg1, v_sg1),
                                     "warp_vs_cpu": (wq, wv, cq, cv)}.items():
            err = errors(q, v, qr, vr)
            one[pair] = {sel: {k: summary(x[mask]) for k, x in err.items()}
                         for sel, mask in [("free", ~is_touch), ("vase_contact", is_touch)] if mask.any()}
        res["one_step"] = one
        # Open loop from each episode's first state.
        wq, wv = warp_open_loop(env, qpos[:, 0], qvel[:, 0], qws[:, 0], acts)
        cq, cv = cpu_open_loop(env._mj_model, qpos[:, 0], qvel[:, 0], qws[:, 0], acts)
        ol = {}
        curves = {}
        for pair, (q, v, qr, vr) in {"warp_vs_sg": (wq, wv, qpos[:, 1:], qvel[:, 1:]),
                                     "cpu_vs_sg": (cq, cv, qpos[:, 1:], qvel[:, 1:]),
                                     "warp_vs_cpu": (wq, wv, cq, cv)}.items():
            pos = errors(q, v, qr, vr)["robot_pos_m"]  # (E, T)
            curves[f"{label}/{pair}"] = pos
            vase = errors(q, v, qr, vr)["vase_pos_m"]
            ol[pair] = {sel: {f"{t * STEP_S:g}s": {"robot_pos_m": summary(pos[mask, t - 1]),
                                                   "vase_pos_m": summary(vase[mask, t - 1])}
                              for t in (10, 50, T)}
                        for sel, mask in [("random", ~seek), ("seek_vase", seek)]}
            ol[pair]["curve_median_robot_pos_m"] = {sel: np.median(pos[mask], axis=0).tolist()
                                                    for sel, mask in [("random", ~seek), ("seek_vase", seek)]}
        res["open_loop"] = ol
        all_curves.update(curves)
        results["models"][label] = res
        print(f"\n=== our model: {label} ===")
        for k, (a, b) in res["param_diff"].items():
            print(f"  differs: {k}: ours {a}  sg {b}")
        for pair, d in one.items():
            for sel, m in d.items():
                print(f"  one step {pair:12s} {sel:13s} robot pos median {m['robot_pos_m']['median']:.1e} "
                      f"max {m['robot_pos_m']['max']:.1e} m | vel max {m['robot_vel_mps']['max']:.1e} m/s | "
                      f"vase pos max {m['vase_pos_m']['max']:.1e} m")
        for pair in ol:
            for sel in ("random", "seek_vase"):
                print(f"  open loop {pair:12s} {sel:10s} robot pos median/max after 0.2 s, 1 s, 5 s: " + ", ".join(
                    f"{ol[pair][sel][t]['robot_pos_m']['median']:.1e}/{ol[pair][sel][t]['robot_pos_m']['max']:.1e}"
                    for t in ("0.2s", "1s", f"{T * STEP_S:g}s")))
    print(f"\nSG robot motion per step: median {scale['robot_step_m']['median']:.1e} m, "
          f"max {scale['robot_step_m']['max']:.1e} m; touch steps {results['touch_steps']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    np.savez(args.out.with_suffix(".npz"), seek=seek, step_s=STEP_S, **all_curves)
    print(f"wrote {args.out} and {args.out.with_suffix('.npz')}")


if __name__ == "__main__":
    main()
