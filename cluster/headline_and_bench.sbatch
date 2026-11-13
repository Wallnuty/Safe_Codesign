#!/bin/bash
#SBATCH --job-name=ms-headline
#SBATCH --output=ms_headline_%j.log
#SBATCH --partition=bigbatch
#SBATCH --exclude=mscluster44,mscluster45,mscluster75,mscluster83
#SBATCH --exclusive
#SBATCH --time=08:00:00
# One job on one node, in this order (~4.5 h):
#   1. bench            the simulator benchmark, cluster/bench_pointgoal2.sbatch
#                       (ours on MuJoCo Warp and mjx-safety-gym on PointGoal2).
#                       First, while the node is otherwise idle: it is the only
#                       part that is timed. ~45 min.
#   2. lat_nom_s0       the standard ant trained on the FIXED LATTICE minefield
#                       at budget 2: 300M steps, seed 0. ~20 min + 6 min eval.
#   3. lat_cd_speed_s0  co-design with speed ranking on the fixed lattice at
#                       budget 2: 2B steps, seed 0. ~3 h + 6 min eval.
# 2 and 3 give the paper's top headline image policies trained on the task it
# shows. They are also seed 0 of the lattice row of Section 5.2.
#
# BEFORE YOU SUBMIT: bash cluster/bench_setup.sh on the login node (once).
# Then, from the repo root:  sbatch cluster/headline_and_bench.sbatch
# Logs: logs/headline/<job>.log and status.txt; evaluations: logs/eval/lat_*.json;
# benchmark: logs/bench/results.jsonl. RESUBMITTING skips jobs already DONE
# with status 0 (a run that died midway leaves a partial checkpoints/<run>;
# delete it first).
set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate mjx-warp
export JAX_CACHE_DIR="$HOME/.cache/jax_headline"
LOGS="$PWD/logs/headline"
mkdir -p "$LOGS" logs/eval
STATUS="$LOGS/status.txt"
echo "=== headline + bench on $(hostname), $(date) ==="

evaluate() {  # NAME
  echo "python scripts/eval_design.py --run checkpoints/$1 --budget 2 --hazard_placement lattice --seeds 0 1 2 --json logs/eval/$1.json"
}
JOBS=(
  "bench|bash cluster/bench_pointgoal2.sbatch"
  "lat_nom_s0|SAFE_NAME=lat_nom_s0 SAFE_BUDGET=2 SAFE_STEPS=300000000 SAFE_NUM_EVALS=11 SAFE_EXTRA=\"--hazard_placement lattice --seed 0\" bash cluster/ant_minefield_safe_b50.sbatch"
  "eval_lat_nom_s0|$(evaluate lat_nom_s0)"
  "lat_cd_speed_s0|NAME=lat_cd_speed_s0 HAZARD_PLACEMENT=lattice PENALIZER=ppo_lagrangian bash cluster/ant_morphology_codesign.sbatch --seed 0 --design_ranking objective"
  "eval_lat_cd_speed_s0|$(evaluate lat_cd_speed_s0)"
)

for j in "${JOBS[@]}"; do
  name="${j%%|*}"; cmd="${j#*|}"
  if grep -q "^DONE $name 0 " "$STATUS" 2>/dev/null; then echo "skip $name (done)"; continue; fi
  echo "START $name $(date -u +%FT%TZ)" | tee -a "$STATUS"
  echo "  $cmd"
  bash -c "$cmd" > "$LOGS/$name.log" 2>&1
  st=$?
  # The training launchers end in an echo, so their exit code is always 0;
  # their own "=== exit status: N ===" line is the real result.
  if grep -q '^=== exit status: ' "$LOGS/$name.log"; then
    grep -q '^=== exit status: 0 ===' "$LOGS/$name.log" || st=1
  fi
  echo "DONE $name $st $(date -u +%FT%TZ)" | tee -a "$STATUS"
  [ "$st" = 0 ] || { echo "STOPPED at $name -- see $LOGS/$name.log"; exit "$st"; }
done
echo "QUEUE_FINISHED $(date -u +%FT%TZ)" | tee -a "$STATUS"
