"""Small floorless renders of evolved bodies for the method diagram (Figure 2).

    MUJOCO_GL=glfw python scripts/analysis/method_thumbnails.py
    # the poster's body lineup (2026-11-13): sharper, plus the standard ant
    MUJOCO_GL=glfw python scripts/analysis/method_thumbnails.py --standard \
        --runs cd_speed_s2 cd_unc_s0 cd_ff_s1 --size 600 800 --out poster/assets

Writes <out>/method_body_<run>.png (and method_body_standard.png): each body in
ant.xml's standing pose on a white background, from one camera distance and one
image size, so the sizes compare. Reuses render_bodies.py's design loading and
scene setup.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import mujoco as mj
import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from render_bodies import XML, evolved_genes, plain_scene  # noqa: E402

from mjx_safety_gym import morphology as morphology_lib  # noqa: E402

RUNS = ["cd_speed_s0", "cd_ff_s1", "cd_ff_s0", "cd_unc_s2"]  # long legs, ball, small, heavy
OUT = pathlib.Path("paper/gecco_draft/figures")


def thumbnail(genes, size=(300, 400)) -> np.ndarray:
    """Image of the body `genes` describes; size is (height, width) in pixels."""
    spec = mj.MjSpec.from_file(str(XML))
    morphology_lib.apply_morphology(spec, morphology_lib.MorphologySpec(genes))
    plain_scene(spec)
    # The offscreen framebuffer must hold the image (MuJoCo's default is 640 x 480).
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, size[0])
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, size[1])
    m = spec.compile()
    m.geom_group[m.geom("floor").id] = 3  # a group the camera does not draw: the body alone
    d = mj.MjData(m)
    d.qpos[:] = m.numeric("init_qpos").data[: m.nq]
    mj.mj_forward(m, d)
    cam = mj.MjvCamera()
    cam.lookat[:] = [d.qpos[0], d.qpos[1], d.qpos[2] - 0.01]
    cam.distance, cam.azimuth, cam.elevation = 0.9, 90.0, -15.0
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    # A renderer per body: mj.Renderer draws with the model it was created with.
    with mj.Renderer(m, *size) as renderer:
        renderer.update_scene(d, cam, scene_option=opt)
        return renderer.render()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=RUNS, help="co-design runs under checkpoints/cluster")
    ap.add_argument("--standard", action="store_true", help="also render the standard ant (every gene 0.5)")
    ap.add_argument("--size", type=int, nargs=2, default=(300, 400), metavar=("H", "W"))
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bodies = [("standard", morphology_lib.MorphologySpec.nominal().genes)] if args.standard else []
    bodies += [(run, evolved_genes(pathlib.Path("checkpoints/cluster") / run)) for run in args.runs]
    for name, genes in bodies:
        img = thumbnail(genes, tuple(args.size))
        # Trim the white margin so the TikZ node sizes the body, not the background.
        mask = (img < 245).any(axis=2)
        ys, xs = np.where(mask)
        pad = 6
        crop = img[max(0, ys.min() - pad):ys.max() + pad, max(0, xs.min() - pad):xs.max() + pad]
        out = args.out / f"method_body_{name}.png"
        Image.fromarray(crop).save(out)
        print(f"wrote {out} {crop.shape[1]}x{crop.shape[0]}")


if __name__ == "__main__":
    main()
