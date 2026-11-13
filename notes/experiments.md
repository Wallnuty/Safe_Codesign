# Experiments (2026-10-19)

All on the random minefield, budget 2, 3 seeds each:

| Condition | Question it answers |
|---|---|
| Nominal ant, PPO-Lagrangian | the fixed-body baseline |
| Co-design, speed ranking (Schaff) | does co-design beat the fixed body? |
| Co-design, feasibility-first ranking | does the design search need to know about the constraint? |
| Each evolved body retrained from scratch | is it the body, or the extra training? |
| Unconstrained co-design | does safety change which body evolves? |
| Unconstrained body retrained with the constraint | is evolving under the constraint better than adding safety afterwards? |
| Simulator benchmark | MorphoSafety vs mjx-safety-gym vs Safety-Gymnasium, same tasks and physics |

Everything except the simulator benchmark finished on the cluster on 2026-10-22. The tables and figures are in `paper/results/` and in the paper's Results section, and the evaluation JSONs are in `logs/cluster_results/eval/`. The checkpoints stay on the cluster until you pull them (below). The half-finished copies in `checkpoints/vast/` are out of date.

All commands below run from `~/MorphologyResearch/MorphoSafety`. Let `PY=~/miniconda3/envs/mjx-warp/bin/python`.

## Watch the environments (MuJoCo viewer)

`main.py` replays a trained policy in a viewer window. Without `--checkpoint` it replays the newest checkpoint for the robot, or random actions if none exist. `JAX_PLATFORMS=cpu` keeps the replay in real time; on the GPU the viewer runs in slow motion.

Add any of these to a command:
- `--deterministic`: show the mean action instead of a sample.
- `--duration 60`: how long to run, in seconds.
- `--seed N`: a different layout or episode.

**LaserField** (sparse movie lasers):
```
JAX_PLATFORMS=cpu $PY main.py --robot ant --task laserfield --beam_obs segments \
  --checkpoint checkpoints/laserfield_v2_b1_300M
```

**LaserWeb** (dense ant-scale web):
```
JAX_PLATFORMS=cpu $PY main.py --robot ant --task laserweb --web_style ant --web_obs objects \
  --num_beams 16 --checkpoint checkpoints/antweb_v10C_n16
```

**Random minefield results.** First pull the newest checkpoint of each run from the cluster (~230 MB):
```
eval "$(ssh-agent -s)" && ssh-add ~/.ssh/id_ed25519
bash cluster/pull_checkpoints.sh
```

One command per row of the results table, for seed 0 (change `_s0` to `_s1` or `_s2` for the others). Co-design runs need `--design_from` to show their evolved body. Retrained runs load theirs from `fixed_body.npz` by themselves.
```
F="--robot ant --task minefield --hazard_placement random"
# Nominal body
JAX_PLATFORMS=cpu $PY main.py $F --checkpoint checkpoints/cluster/nom_s0
# Co-design, speed ranking
JAX_PLATFORMS=cpu $PY main.py $F --design_from checkpoints/cluster/cd_speed_s0 --checkpoint checkpoints/cluster/cd_speed_s0
# Co-design, feasibility first
JAX_PLATFORMS=cpu $PY main.py $F --design_from checkpoints/cluster/cd_ff_s0 --checkpoint checkpoints/cluster/cd_ff_s0
# Speed-ranked body, retrained
JAX_PLATFORMS=cpu $PY main.py $F --checkpoint checkpoints/cluster/fx_cd_speed_s0
# Feasibility-first body, retrained
JAX_PLATFORMS=cpu $PY main.py $F --checkpoint checkpoints/cluster/fx_cd_ff_s0
# Unconstrained co-design
JAX_PLATFORMS=cpu $PY main.py $F --design_from checkpoints/cluster/cd_unc_s0 --checkpoint checkpoints/cluster/cd_unc_s0
# Unconstrained body + constraint
JAX_PLATFORMS=cpu $PY main.py $F --checkpoint checkpoints/cluster/fx_cd_unc_s0
```

## Evaluate (numbers, many episodes)

`scripts/eval_design.py` reports return, speed, cost, hazard steps, hazard-free %, flipped %, out-of-bounds % and under-budget %. A co-design run is scored on its evolved body, a single-body run on its own body. Add `--json <file>` to save the results.

```
$PY scripts/eval_design.py --task laserfield --beam_obs segments \
  --run checkpoints/laserfield_v2_b1_300M --budget 1 --seeds 0 1 2
$PY scripts/eval_design.py --task laserweb --web_style ant --web_obs objects \
  --run checkpoints/antweb_v10C_n16 --budget 3 --seeds 0 1 2
$PY scripts/eval_design.py --task minefield --hazard_placement random \
  --run checkpoints/cluster/cd_ff_s1 --budget 2 --seeds 0 1 2
```

Without `JAX_PLATFORMS=cpu` it uses the GPU, which is much faster here; with it, it runs on the CPU.

## Train

Defaults supply the rest: 4096 envs, MuJoCo Warp, flip and exit cost 50, the 7×7 foot grid.

LaserField:
```
$PY -u -m mjx_safety_gym.algorithms.train_ppo --robot ant --task laserfield --beam_obs segments \
  --safety_budget 1 --matmul_precision highest --num_timesteps 300000000 --num_evals 31 \
  --checkpoint_logdir $PWD/checkpoints/laserfield_b1_300M
```

LaserWeb:
```
$PY -u -m mjx_safety_gym.algorithms.train_ppo --robot ant --task laserweb --web_style ant --web_obs objects \
  --safety_budget 3 --lagrangian_multiplier_max 1.5 --matmul_precision highest \
  --num_timesteps 300000000 --num_evals 31 --checkpoint_logdir $PWD/checkpoints/laserweb_ant_b3_300M
```

Random minefield, nominal ant (add `--body_from checkpoints/<co-design run>` to train an evolved body instead):
```
$PY -u -m mjx_safety_gym.algorithms.train_ppo --robot ant --task minefield --hazard_placement random \
  --safety_budget 2 --matmul_precision highest --num_timesteps 300000000 --num_evals 11 \
  --checkpoint_logdir $PWD/checkpoints/minefield_random_b2_300M
```

Random minefield, co-design. Use `--design_ranking objective` for speed ranking, and `--seed N` for other seeds. It takes about 2 h on a 3090.
```
$PY -u -m mjx_safety_gym.algorithms.train_ppo --robot ant --task minefield --hazard_placement random \
  --safety_budget 2 --design_optimization --num_morphologies 64 --design_components 8 --design_lr 0.08 \
  --design_updates_per_eval 3 --num_evals 41 --num_timesteps 2000000000 \
  --chop_freq 200000000 --steps_before_design_update 200000000 --steps_after_design_update 300000000 \
  --design_ranking feasibility_first --num_eval_envs 64 --num_eval_episodes 5 \
  --matmul_precision highest --checkpoint_logdir $PWD/checkpoints/cd_ff_random_b2
```

## Paper

`paper/gecco_draft/main.tex` has Algorithm 1, short plain-language pseudocode of the method. The Method text explains the feasibility-first ranking, and the Setup lists the conditions above.

## Comparisons

- the nominal ant with PPO-Lagrangian (does the body matter at all?)
- the evolved body retrained from scratch (better body, or just more training?)
- unconstrained co-design (does safety change which body evolves?)
- speed-only vs feasibility-first ranking (does the search need constraint handling?)

## Headline images and the simulator benchmark (2026-10-25)

One cluster job runs the GPU half of the benchmark and trains the policies for the top headline image on the task it shows, the fixed lattice: the standard ant (300M) and speed-ranked co-design (2B), both at budget 2, seed 0. It takes about 4.5 h.
```
# laptop: send the scripts (start ssh-agent first)
rsync -az --relative cluster/headline_and_bench.sbatch cluster/bench_pointgoal2.sbatch cluster/bench_setup.sh scripts/bench/ ssnyman@146.141.21.100:MorphoSafety/
# cluster login node
cd ~/MorphoSafety && bash cluster/bench_setup.sh && sbatch cluster/headline_and_bench.sbatch
# laptop, when it is done
bash cluster/pull_checkpoints.sh lat_nom_s0 lat_cd_speed_s0
rsync -az ssnyman@146.141.21.100:MorphoSafety/logs/bench/results.jsonl logs/cluster_results/report_root/bench/
rsync -az ssnyman@146.141.21.100:'MorphoSafety/logs/eval/lat_*.json' logs/cluster_results/report_root/eval_lattice/
bash scripts/analysis/make_teaser.sh top
$PY scripts/analysis/overnight_report.py --root logs/cluster_results/report_root --out paper/results --paper_dir paper/gecco_draft
```
The CPU row (Safety-Gymnasium) was measured on the laptop with `bash scripts/bench/run_sg_laptop.sh`. Keep it at 8 workers or fewer: each takes about 0.64 GB, and 20 of them crashed the 10 GB WSL VM.

Physics agreement with Safety-Gymnasium (paper Appendix A, Figure fig:physics; laptop, about 3 min):
```
# sg env, CPU: 64 rollouts of 5 s, half random actions, half pushing vases
~/miniconda3/envs/sg/bin/python scripts/bench/physics_sg_record.py --out logs/cluster_results/report_root/bench/physics_sg_pointgoal2.npz
# mjx-warp env, GPU: replays them on MuJoCo Warp and on CPU MuJoCo 3
~/miniconda3/envs/mjx-warp/bin/python scripts/bench/physics_agreement.py --sg logs/cluster_results/report_root/bench/physics_sg_pointgoal2.npz --out logs/cluster_results/report_root/bench/physics_agreement.json
```
Result (2026-10-27): the compiled models differ only in the vase mass, 8 g in ours (and in mjx-safety-gym) against Safety-Gymnasium's 8 mg. The mass is set on the vase body, where MuJoCo ignores it, so the geom takes point.xml's default density of 1. With the mass matched, one step agrees to 5e-8 m (float32), and CPU MuJoCo 3 reproduces Safety-Gymnasium to 1e-12 m over 5 s. The heavy vases only matter on contact. Warp's float32 numbers move slightly from run to run.

**The headline figure since 2026-10-27** is `bash scripts/analysis/make_teaser_paths.sh`. It takes about 5 min to render; the search takes about 25 min when the search50_* dirs are missing. Three stacked top-down strips of the SAME random field, each with the torso's dotted path and a red cross per foot entry into a hazard:
- standard ant nom_s0 (median seed by cost);
- speed-ranked cd_speed_s2 (median seed);
- the ball-shaped feasibility-first cd_ff_s1 (the user's pick, its best seed).

The layout is the most TYPICAL one, not the most flattering (user): of the 84 layouts all three cross, the one where each ant's hazard-entry count is closest to its own average. The averages, counted at every physics step, are 7.5 / 4.9 / 0.5. Layout 23 gives 7 / 5 / 0, and 9.6 / 7.0 / 21.7 s. Count at every step (`--every 1`): at 25 fps the speed-ranked ant's entries were undercounted by about a fifth. The stills come from `render_cycles.py --overview X0 X1 Y0 Y1 --ground light`: an orthographic camera, dark legs, a high sun, and hazard discs lifted 0.5 mm off the ground (they z-fought).

Superseded: `scripts/analysis/make_teaser.sh top|bottom` made the old same-distance close-ups (figures/teaser_lattice.png, teaser_random.png; no longer in the paper). It rolls out each ant on 40 seeds, finds the best moment where the two are at the same distance along the corridor (the evolved ant over a hazard the standard ant goes around, or threading a gap the standard ant avoids), and renders both from one camera.
