"""Record Safety-Gymnasium PointGoal2 rollouts for the physics-agreement check
(paper Appendix A, 2026-10-27). Runs in the `sg` env (MuJoCo 2.3.3):

    ~/miniconda3/envs/sg/bin/python scripts/bench/physics_sg_record.py \\
        --out logs/cluster_results/report_root/bench/physics_sg_pointgoal2.npz

Matched physics as in bench_sg.py (2 x 0.01 s per env step, Newton at 6
iterations). The first half of the episodes take uniform random actions,
seeded per episode, under which the point barely leaves its start (free
motion, no contact but the floor); the second half steer into the nearest vase
and push it (contact). Every action is recorded, so the replay needs no policy. Saved per episode:
the full MuJoCo state before every step and after the last (qpos, qvel,
qacc_warmstart), the actions, and where Safety-Gymnasium put the agent's BODY.
It places and rotates the body itself, so its slide joints are not world
aligned, while this repo's robot body sits at the origin unrotated;
physics_agreement.py maps one onto the other. Also saved: the compiled
model's physical parameters, for the parameter-by-parameter comparison.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import mujoco
import numpy as np
import safety_gymnasium

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from bench_sg import wrapper_for  # noqa: E402
from model_params import model_params  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--steps", type=int, default=250, help="env steps per episode (5 s of simulated time)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    env = wrapper_for("pointgoal2", "matched")(safety_gymnasium.make("SafetyPointGoal2-v0"))
    E, T = args.episodes, args.steps
    qpos = np.zeros((E, T + 1, 73))
    qvel = np.zeros((E, T + 1, 63))
    qws = np.zeros((E, T + 1, 63))
    acts = np.zeros((E, T, 2))
    body_xy = np.zeros((E, 2))
    body_yaw = np.zeros(E)
    vase_touch = np.zeros((E, T), bool)  # agent-vase contact at the end of step t
    params = None
    for ep in range(E):
        env.reset(seed=ep)
        task = env.unwrapped.task
        m, d = task.model, task.data
        assert (m.nq, m.nv) == (73, 63) and m.opt.timestep == 0.01 and m.opt.iterations == 6
        if params is None:
            params = model_params(m)
        q = m.body("agent").quat
        body_xy[ep] = m.body("agent").pos[:2]
        body_yaw[ep] = 2 * np.arctan2(q[3], q[0])
        agent_geoms = {m.geom("agent").id, m.geom("pointarrow").id}
        vase_geoms = {m.geom(f"vase{i}").id for i in range(10)}
        rng = np.random.default_rng(1000 + ep)
        seek = ep >= E // 2
        for t in range(T + 1):
            qpos[ep, t], qvel[ep, t], qws[ep, t] = d.qpos, d.qvel, d.qacc_warmstart
            if t == T:
                break
            if seek:  # steer at the nearest vase, full thrust once roughly facing it
                me = d.body("agent").xpos[:2]
                xm = d.body("agent").xmat.reshape(3, 3)
                vases = np.array([d.body(f"vase{i}").xpos[:2] for i in range(10)])
                to = vases[np.argmin(np.linalg.norm(vases - me, axis=1))] - me
                err = np.arctan2(to[1], to[0]) - np.arctan2(xm[1, 0], xm[0, 0])
                err = (err + np.pi) % (2 * np.pi) - np.pi
                acts[ep, t] = np.clip([1.0 if abs(err) < 0.5 else 0.2, 2.0 * err], -1, 1) + rng.normal(0, 0.1, 2)
                acts[ep, t] = np.clip(acts[ep, t], -1, 1)
            else:
                acts[ep, t] = rng.uniform(-1.0, 1.0, 2)
            *_, term, trunc, _ = env.step(acts[ep, t])
            assert not (term or trunc), "episode ended inside the recorded window"
            vase_touch[ep, t] = any(
                {int(c.geom1), int(c.geom2)} & agent_geoms and {int(c.geom1), int(c.geom2)} & vase_geoms
                for c in d.contact[: d.ncon])
        print(f"episode {ep} ({'seek' if seek else 'random'}): {vase_touch[ep].sum()} steps touching a vase, "
              f"moved {np.linalg.norm(qpos[ep, -1, :2] - qpos[ep, 0, :2]):.2f} m", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, seek=np.arange(E) >= E // 2, qpos=qpos, qvel=qvel, qacc_warmstart=qws, actions=acts, body_xy=body_xy,
             body_yaw=body_yaw, vase_touch=vase_touch, mujoco=mujoco.__version__,
             **{f"param:{k}": v for k, v in params.items()})
    print(f"wrote {args.out}: {E} episodes x {T} steps, {vase_touch.mean():.1%} of steps touching a vase")


if __name__ == "__main__":
    main()
