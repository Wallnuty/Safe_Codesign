# Safe Co-Design: Optimising Robot Morphology and Controller under a Safety Budget

**Sam Snyman**, University of the Witwatersrand, Johannesburg, South Africa

[Paper (PDF)](paper/safe_codesign.pdf) · [Poster (PDF)](poster/poster.pdf) · [Citation](#citation)

![The standard ant and two evolved ants crossing the same random hazard field](docs/teaser.png)

*The standard ant and two evolved ants cross the same random hazard field, seen from above. Dots trace each torso, and red crosses mark a foot stepping into a hazard. The long-legged ant evolved with speed ranking is fastest and enters fewer hazards. The compact ant evolved with feasibility-first ranking enters none, but is slowest.*

Safe reinforcement learning trains a robot's controller to keep a cost, such as stepping in hazards, under a budget, but always for a fixed body. This repository co-designs the **body** (seven limb and torso dimensions of a quadruped) together with its **controller** under a safety budget:
- **Design search:** a Gaussian-mixture distribution over body designs is updated by score-function gradients, following Schaff et al. (2019).
- **Shared controller:** one design-conditioned PPO-Lagrangian controller, with one Lagrange multiplier per mixture component, trains on 64 bodies at once on one GPU.
- **Ranking:** bodies are ranked feasibility first, i.e. safe and arriving before over budget before not arriving.

On a hazard-field crossing task with random layouts:
- **Faster and safer:** retrained from scratch with the same training as the standard ant, the evolved body crosses **35% faster at 32% lower cost**. Co-design itself cuts the cost by **59%**.
- **Constraint handling matters:** ranking bodies by speed alone ends 2.6× over the budget. Feasibility-first ranking brings **85%** of environments within it, though by evolving slower bodies.

## Installation

You need Linux, an NVIDIA GPU with a CUDA 12 driver (training runs on [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)), and Python 3.11. The results were produced on RTX 3090s; a 6 GB laptop GPU runs the short checks below.

```bash
conda create -n safe-codesign python=3.11 -y && conda activate safe-codesign
pip install -r requirements-lock.txt   # the exact versions behind the paper's results
pip install --no-deps -e .
python -c "import jax; print(jax.devices())"   # should list a CUDA device
```

`pip install -e ".[cuda]"` also works and installs from the pins in `pyproject.toml`. The Python package is imported as `mjx_safety_gym`.

## Quick check

A short run (about 5 minutes) of the standard ant, then its policy in the viewer:

```bash
STEPS=20000000 NUM_EVALS=3 RUN_NAME=quick bash experiments/train_standard.sh 0
JAX_PLATFORMS=cpu python main.py --robot ant --task minefield --hazard_placement random --checkpoint checkpoints/quick
```

`main.py` needs a display. `scripts/render_rollout.py` renders a rollout to a GIF offscreen.

## Reproducing the paper

Each paper condition has a launcher in `experiments/`, with the paper's settings as defaults. Every condition has three training seeds (0, 1, 2), and each run has the same name as in the paper.

| Paper condition | Command | Runs | Time on one RTX 3090 |
|---|---|---|---|
| Standard ant, PPO-Lagrangian | `bash experiments/train_standard.sh SEED` | `nom_s*` | ~20 min |
| Co-design, speed ranking | `bash experiments/train_codesign.sh speed SEED` | `cd_speed_s*` | ~2.8 h |
| Co-design, feasibility-first ranking | `bash experiments/train_codesign.sh ff SEED` | `cd_ff_s*` | ~2.8 h |
| Co-design, no safety constraint | `bash experiments/train_codesign.sh unc SEED` | `cd_unc_s*` | ~2.8 h |
| Evolved body, retrained from scratch | `bash experiments/retrain_body.sh cd_speed_s0 0` (etc.) | `fx_cd_*` | ~20 min |

Evaluate a run as in the paper, with 1,536 stochastic episodes on fresh layouts and the evolved body for a co-design run (about 6 minutes per run on an RTX 3090):

```bash
bash experiments/evaluate.sh nom_s0 cd_speed_s0
```

`bash experiments/run_all.sh` trains and evaluates all 21 runs in order, about 30 hours on one RTX 3090. It skips runs that are already evaluated, so it can be restarted.
- Runs go to `checkpoints/<run>`.
- Training logs go to `logs/paper/queue/<run>.log`, evaluations to `logs/paper/eval/<run>.json`.
- `DRY_RUN=1` prints the commands without running them.
- `STEPS`, `NUM_ENVS` and similar environment variables shrink runs, for example on smaller GPUs; the defaults are the paper's.

### Tables and figures

`results/` ships the evaluations and training logs of the paper's 21 runs, so every table and figure regenerates without retraining:

```bash
python scripts/analysis/overnight_report.py --root results --out results/figures
```

This writes:
- the main results table (`main_table.md`, `main_table.tex`);
- the per-run table and the evolved bodies table;
- speed against cost (`speed_vs_cost.pdf`), the design genes over training (`gene_trajectories.pdf`) and co-design over training (`codesign_curves.pdf`);
- the simulator throughput table.

To build the same from your own runs, point `--root` at `logs/paper`.

Figures that need trained checkpoints:
- `scripts/analysis/render_bodies.py`: renders of the evolved bodies.
- `scripts/analysis/make_teaser_paths.sh`: the headline figure above. It also needs `pip install usd-core==24.11`, and Blender as a Python module for the path-traced stills, in its own Python 3.11 environment: `pip install bpy==4.5.14` there (on a headless machine also `conda install -c conda-forge xorg-libsm xorg-libice xorg-libxt`), with `BLENDER` pointing at that environment's Python.

### Simulator throughput (Appendix A)

The benchmark measures PointGoal2 with matched physics and random actions, in environment steps per second:

```bash
# ours, MuJoCo Warp
JAX_DEFAULT_MATMUL_PRECISION=default python scripts/bench/bench_morphosafety.py \
    --task pointgoal2 --impl warp --envs 256 1024 4096 --njmax 512 --out results/bench/results_warp.jsonl
# mjx-safety-gym 0.1.6 (MJX-JAX), in its own environment, since its package has the same name
conda create -n mjxsg python=3.11 -y && conda run -n mjxsg pip install "mjx-safety-gym==0.1.6" "jax[cuda12]==0.6.0"
(cd /tmp && conda run -n mjxsg python -I "$OLDPWD/scripts/bench/bench_mjxsg.py" --envs 256 1024 4096 --out "$OLDPWD/results/bench/results.jsonl")
# Safety-Gymnasium 1.0.0 (CPU MuJoCo), 8 worker processes
bash scripts/bench/run_sg.sh
```

## Repository layout

```
mjx_safety_gym/     the package: environments (envs/, the hazard field is minefield.py),
                    body morphology (morphology.py), the design search (design.py),
                    PPO and PPO-Lagrangian (algorithms/), MuJoCo Warp/MJX backend
experiments/        launchers for every paper run, with the paper's settings
scripts/            evaluation (eval_design.py), analysis/ (tables, figures, renders),
                    bench/ (simulator throughput), path-traced rendering (export_usd.py,
                    render_cycles.py)
results/            evaluations (eval/), training logs (queue/) and benchmark records
                    (bench/) of the paper's runs
main.py             viewer for a trained policy
paper/, poster/     the paper and the poster (PDF)
```

## Citation

```bibtex
@techreport{snyman2026safecodesign,
  title       = {Safe Co-Design: Optimising Robot Morphology and Controller under a Safety Budget},
  author      = {Snyman, Sam},
  institution = {University of the Witwatersrand},
  year        = {2026},
  url         = {https://github.com/Wallnuty/Safe_Codesign}
}
```

## Acknowledgements and license

This code is a fork of [mjx-safety-gym](https://github.com/mvdhart/mjx-safety-gym) and is released under the same Apache 2.0 license (see `LICENSE` and `NOTICE`). It builds on:
- the co-design algorithm of Schaff et al., *Jointly Learning to Construct and Control Agents using Deep Reinforcement Learning* (ICRA 2019);
- the [Safety-Gymnasium](https://github.com/PKU-Alignment/safety-gymnasium) ant;
- MuJoCo and MuJoCo Warp;
- the PPO-Lagrangian implementation of Wendl et al., *Safe Exploration via Policy Priors* (ICLR 2026), and Brax's PPO.

The training runs used the University of the Witwatersrand's GPU cluster.
