"""Physical parameters of a compiled PointGoal2 model, keyed by canonical
names, so Safety-Gymnasium's model and this repo's can be compared field by
field (physics_sg_record.py, physics_agreement.py; 2026-10-27).

Pure numpy + mujoco: it runs in both the `sg` env (MuJoCo 2.3.3) and ours.
"""
from __future__ import annotations

import re

import numpy as np

OPT_FIELDS = ["timestep", "gravity", "wind", "density", "viscosity", "impratio", "tolerance",
              "iterations", "integrator", "cone", "jacobian", "solver", "o_margin",
              "o_solref", "o_solimp", "disableflags", "enableflags"]


def canonical(name: str, kind: str) -> str | None:
    """This repo's names: Safety-Gymnasium's agent -> robot, vaseN -> vase_N
    (geom vase_N_geom, joint vase_N_joint). Everything else keeps its name."""
    if name == "agent":
        return "robot"
    m = re.fullmatch(r"vase_?(\d+)(_geom|_joint)?", name)
    if m:
        return f"vase_{m.group(1)}" + {"body": "", "geom": "_geom", "joint": "_joint"}[kind]
    return name


def model_params(m) -> dict[str, np.ndarray]:
    """Everything that collides or moves: the robot and vase bodies, every
    colliding geom (hazards and goal have contype = conaffinity = 0), all
    joints and actuators, and the global options."""
    out = {}
    for i in range(m.nbody):
        key = canonical(m.body(i).name, "body")
        if key == "robot" or key.startswith("vase_"):
            out[f"body/{key}/mass"] = m.body_mass[i]
            out[f"body/{key}/inertia"] = m.body_inertia[i]
    for i in range(m.ngeom):
        if not m.geom_contype[i] and not m.geom_conaffinity[i]:
            continue
        key = canonical(m.geom(i).name, "geom")
        # A plane's size is only how it is drawn; it collides as an infinite plane.
        fields = ["friction", "condim", "solref", "solimp", "solmix", "margin", "gap", "priority"]
        if key != "floor":
            fields.append("size")
        for f in fields:
            out[f"geom/{key}/{f}"] = getattr(m, f"geom_{f}")[i]
    for i in range(m.njnt):
        key = canonical(m.joint(i).name, "joint")
        d = m.jnt_dofadr[i]
        n = {0: 6, 1: 3}.get(int(m.jnt_type[i]), 1)
        for f in ["damping", "armature", "frictionloss"]:
            out[f"dof/{key}/{f}"] = getattr(m, f"dof_{f}")[d:d + n]
    for i in range(m.nu):
        key = m.actuator(i).name
        for f in ["gear", "ctrlrange", "forcerange", "gainprm", "biasprm", "dyntype", "gaintype", "biastype"]:
            v = getattr(m, f"actuator_{f}")[i]
            out[f"actuator/{key}/{f}"] = v[:3] if f in ("gainprm", "biasprm") else v
    for f in OPT_FIELDS:
        out[f"opt/{f}"] = getattr(m.opt, f)
    return {k: np.atleast_1d(np.asarray(v, dtype=float)) for k, v in out.items()}
