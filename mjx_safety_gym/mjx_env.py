from typing import Any, Dict, Mapping, Union
from flax import struct
import jax
import mujoco.mjx as mjx

from mjx_safety_gym import backend

Observation = Union[jax.Array, Mapping[str, jax.Array]]


@struct.dataclass
class State:
    data: mjx.Data
    obs: Observation
    reward: jax.Array
    done: jax.Array
    metrics: Dict[str, jax.Array]
    info: Dict[str, Any]


def step(
    model: mjx.Model,
    data: mjx.Data,
    action: jax.Array,
    n_substeps: int = 1,
) -> mjx.Data:
    if backend.active() == "toposim":
        return _toposim_step(model, data, action, n_substeps)

    def single_step(data, _):
        # jax.debug.print("Before replacing ctrl: {x}", x=data.ctrl)
        data = data.replace(ctrl=action)
        # jax.debug.print("Before replacing ctrl: {x}", x=data.ctrl)
        data = mjx.step(model, data)
        return data, None

    return jax.lax.scan(single_step, data, (), n_substeps)[0]


def _toposim_step(model: mjx.Model, data: mjx.Data, action: jax.Array, n_substeps: int) -> mjx.Data:
    """`step` through TopologySimulator (backend 'toposim'): the same calls per world, inside
    the same vmap; the data stays an MJX-JAX container, of which the robot's rows are filled."""
    physics, rows = backend.toposim_physics(model)
    body, geom, site, sensor = rows["body"], rows["geom"], rows["site"], rows["sensor"]

    def single_step(data, _):
        data = data.replace(ctrl=action)
        out = physics(data.qpos, data.qvel, data.ctrl, data.qacc_warmstart)
        data = data.replace(
            qpos=out["qpos"], qvel=out["qvel"], qacc_warmstart=out["qacc_warmstart"],
            xpos=data.xpos.at[body].set(out["xpos"][body]),
            xquat=data.xquat.at[body].set(out["xquat"][body]),
            xmat=data.xmat.at[body].set(out["xmat"][body]),
            geom_xpos=data.geom_xpos.at[geom].set(out["geom_xpos"][geom]),
            geom_xmat=data.geom_xmat.at[geom].set(out["geom_xmat"][geom]),
            site_xpos=data.site_xpos.at[site].set(out["site_xpos"][site]),
            site_xmat=data.site_xmat.at[site].set(out["site_xmat"][site]),
            sensordata=data.sensordata.at[sensor].set(out["sensordata"][sensor]),
            time=data.time + model.opt.timestep,
        )
        return data, None

    return jax.lax.scan(single_step, data, (), n_substeps)[0]
