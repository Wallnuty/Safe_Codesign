"""Poster-only image crops (A3 poster, 2026-11-13).

    cd MorphoSafety && ~/miniconda3/envs/mjx-warp/bin/python poster/make_figures.py

Writes into poster/assets/:
  task_still.png            the path-traced still of the speed-ranked ant straddling a
                            hazard (render_cycles.py --still 105 on the headline layout),
                            cropped to the ant and the field ahead
The paper's own figures, its speed-vs-cost plot included (since 2026-11-24), are reused
as they are; nothing here touches them.
"""
from __future__ import annotations

import pathlib

from PIL import Image

REPO = pathlib.Path(__file__).resolve().parents[1]
OUT = REPO / "poster" / "assets"
STILL = REPO / "renders" / "teaser" / "paths" / "cd_speed_s2" / "still_behind_105.png"


def task_still() -> None:
    im = Image.open(STILL)
    w, h = im.size
    # Keep the ant and the field ahead; drop most of the empty ground at the top.
    im.crop((0, int(0.37 * h), w, h)).save(OUT / "task_still.png")
    print("wrote", OUT / "task_still.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    task_still()
