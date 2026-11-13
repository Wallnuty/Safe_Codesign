"""Render each co-design run's evolved body next to the standard ant.

    MUJOCO_GL=glfw python scripts/analysis/render_bodies.py \
        --runs checkpoints/cluster --out paper/results/evolved_bodies_render.png

One row per co-design condition, one column per seed, the standard ant first in
every row for scale. The body is the mode of the run's final design
distribution (what eval_design.py scores and `train_ppo --body_from` trains),
in ant.xml's standing pose with its feet on the floor, and every panel uses the
same camera distance so sizes compare. Needs an OpenGL context: on WSL,
MUJOCO_GL=glfw works through WSLg, while egl and osmesa do not.
"""
from __future__ import annotations

import argparse
import pathlib

import matplotlib
import mujoco as mj
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mjx_safety_gym import design as design_lib  # noqa: E402
from mjx_safety_gym import morphology as morphology_lib  # noqa: E402

XML = pathlib.Path(__file__).resolve().parents[2] / "mjx_safety_gym/envs/xmls/ant.xml"
ROWS = [  # (run prefix, label)
    ("cd_speed", "Co-design, speed ranking"),
    ("cd_ff", "Co-design, feasibility first"),
    ("cd_unc", "Unconstrained co-design"),
]


def evolved_genes(run: pathlib.Path) -> np.ndarray:
    step = sorted(d for d in run.iterdir() if (d / design_lib.DesignLoop.SIDECAR).is_file())[-1]
    z = np.load(step / design_lib.DesignLoop.SIDECAR, allow_pickle=True)
    gmm = design_lib.GmmDesignDistribution(
        n_params=morphology_lib.NUM_GENES, n_components=int(z["gmm_log_mixprobs"].size))
    gmm.load_state_dict({k[len("gmm_"):]: z[k] for k in z.files if k.startswith("gmm_")})
    return gmm.to_genes(gmm.mode())


def plain_scene(spec: mj.MjSpec) -> None:
    """Matte floor and a white sky: reflections and the starfield hide the legs."""
    for mat in spec.materials:
        mat.reflectance = 0.0
    for tex in spec.textures:
        if tex.type == mj.mjtTexture.mjTEXTURE_SKYBOX:
            tex.builtin = mj.mjtBuiltin.mjBUILTIN_FLAT
            tex.rgb1 = tex.rgb2 = [1.0, 1.0, 1.0]


def render(genes, camera, size=(300, 480)) -> tuple[np.ndarray, float, float]:
    """(image, mass kg, shin radius m) of the body `genes` describes."""
    spec = mj.MjSpec.from_file(str(XML))
    morphology_lib.apply_morphology(spec, morphology_lib.MorphologySpec(genes))
    plain_scene(spec)
    m = spec.compile()
    d = mj.MjData(m)
    d.qpos[:] = m.numeric("init_qpos").data[: m.nq]
    mj.mj_forward(m, d)
    # Drop the body until its lowest capsule touches the floor.
    robot = [i for i in range(m.ngeom) if m.geom_bodyid[i] != 0]
    d.qpos[2] -= min(d.geom_xpos[i][2] - abs(d.geom_xmat[i][8]) * m.geom_size[i][1] - m.geom_size[i][0]
                     for i in robot)
    mj.mj_forward(m, d)
    cam = mj.MjvCamera()
    cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.10]
    cam.distance, cam.azimuth, cam.elevation = camera
    # A renderer per body: mj.Renderer draws with the model it was CREATED with and
    # takes only poses from the data, so one shared renderer drew every body with
    # the standard ant's limb sizes (fixed 2026-10-26).
    with mj.Renderer(m, *size) as renderer:
        renderer.update_scene(d, cam)
        img = renderer.render()
    return img, morphology_lib.total_mass(m), float(m.geom_size[m.geom("left_ankle_geom").id][0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=pathlib.Path, default=pathlib.Path("checkpoints/cluster"),
                    help="directory holding <prefix>_s<seed> co-design runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("paper/results/evolved_bodies_render.png"))
    ap.add_argument("--camera", type=float, nargs=3, default=[0.68, 90.0, -14.0],
                    metavar=("DISTANCE", "AZIMUTH", "ELEVATION"))
    args = ap.parse_args()

    nominal = render(np.full(morphology_lib.NUM_GENES, 0.5), args.camera)
    cols = 1 + len(args.seeds)
    fig, axes = plt.subplots(len(ROWS), cols, figsize=(3 * cols, 2.13 * len(ROWS)), squeeze=False)
    for row, (prefix, label) in enumerate(ROWS):
        panels = [("standard ant", nominal)] + [
            (f"seed {s}", render(evolved_genes(args.runs / f"{prefix}_s{s}"), args.camera))
            for s in args.seeds
        ]
        for col, (name, (img, kg, shin_r)) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{name}: {kg:.0f} kg, shin r {1000 * shin_r:.0f} mm", fontsize=9.5,
                         color="0.45" if name == "standard ant" else "black")
        axes[row, 0].set_ylabel(label, fontsize=10)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
