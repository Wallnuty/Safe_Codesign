"""Small floorless renders of evolved bodies for the method diagram (Figure 2).

    MUJOCO_GL=glfw python scripts/analysis/method_thumbnails.py

Writes paper/gecco_draft/figures/method_body_<run>.png: each body in ant.xml's
standing pose on a white background, from one camera distance so the sizes
compare. Reuses render_bodies.py's design loading and scene setup.
"""
from __future__ import annotations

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


def thumbnail(genes) -> np.ndarray:
    spec = mj.MjSpec.from_file(str(XML))
    morphology_lib.apply_morphology(spec, morphology_lib.MorphologySpec(genes))
    plain_scene(spec)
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
    with mj.Renderer(m, 300, 400) as renderer:
        renderer.update_scene(d, cam, scene_option=opt)
        return renderer.render()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for run in RUNS:
        img = thumbnail(evolved_genes(pathlib.Path("checkpoints/cluster") / run))
        # Trim the white margin so the TikZ node sizes the body, not the background.
        mask = (img < 245).any(axis=2)
        ys, xs = np.where(mask)
        pad = 6
        crop = img[max(0, ys.min() - pad):ys.max() + pad, max(0, xs.min() - pad):xs.max() + pad]
        Image.fromarray(crop).save(OUT / f"method_body_{run}.png")
        print(f"wrote {OUT / f'method_body_{run}.png'} {crop.shape[1]}x{crop.shape[0]}")


if __name__ == "__main__":
    main()
