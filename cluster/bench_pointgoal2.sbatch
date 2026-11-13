#!/bin/bash
#SBATCH --job-name=ms-bench
#SBATCH --output=ms_bench_%j.log
#SBATCH --partition=bigbatch
#SBATCH --exclude=mscluster44,mscluster45,mscluster75,mscluster83
#SBATCH --exclusive
#SBATCH --time=03:00:00
# Physics throughput on Safety Gym's PointGoal2, the one task all three systems
# implement (paper Section 5.3, Table tab:throughput):
#   ours                MuJoCo Warp, GPU
#   mjx-safety-gym      0.1.6, MJX-JAX, GPU ("patched" = without its leftover
#                       jax.debug.print; "shipped" = as installed)
# Safety-Gymnasium, the CPU row, runs on the laptop: scripts/bench/run_sg_laptop.sh.
# Matched physics everywhere: 2 x 0.01 s per env step, Newton solver at 6/8
# iterations, random actions. Timing code: scripts/bench/harness.py, shared by
# both GPU systems.
#
# --exclusive: nothing else may share the GPU or the host while it is timed.
# Takes well under an hour.
#
# BEFORE YOU SUBMIT: bash cluster/bench_setup.sh on the login node (once).
# Then, from the repo root:  sbatch cluster/bench_pointgoal2.sbatch
# Results: logs/bench/results.jsonl (one JSON line per configuration) and
# logs/bench/machine.txt. Resubmitting appends; delete the file to start over.
#
# Settings (environment variables, passed through by sbatch):
#   NJMAX   MuJoCo Warp constraint rows per world (default 512). PointGoal2's ten
#           colliding vases overflow the training default of 256: Warp then drops
#           constraint rows (wrong physics) and prints a warning per world and step,
#           which made it SLOWER (laptop 2026-10-25: 30.9k steps/s at 256 rows vs
#           45.7k at 512, 1024 envs; 512 and 1024 rows: no overflow). That
#           invalidated our rows of the 2026-10-25 run. 512 is the smallest size
#           that fits. The job FAILS if Warp reports a constraint or contact overflow.
#   ONLY    "ours" re-measures only our row (skips mjx-safety-gym)
#   OUT     results file (default logs/bench/results.jsonl)
# Re-measuring our row:  ONLY=ours OUT=logs/bench/results_warp.jsonl sbatch cluster/bench_pointgoal2.sbatch
set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
REPO="$PWD"
OUT="${OUT:-$REPO/logs/bench/results.jsonl}"
case "$OUT" in /*) ;; *) OUT="$REPO/$OUT" ;; esac
NJMAX="${NJMAX:-512}"
ONLY="${ONLY:-all}"
mkdir -p "$REPO/logs/bench"
source ~/miniconda3/etc/profile.d/conda.sh
BASE="$(conda info --base)"
[ -x "$BASE/envs/mjxsg/bin/python" ] || { echo "ABORT: env mjxsg missing; run cluster/bench_setup.sh on the login node"; exit 1; }

{
  echo "date: $(date -u +%FT%TZ)  node: $(hostname)  job: ${SLURM_JOB_ID:-}"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket'
  echo "affinity cpus: $(python3 -c 'import os; print(len(os.sched_getaffinity(0)))')"
  free -g | head -2
} > "$REPO/logs/bench/machine.txt" 2>&1
cat "$REPO/logs/bench/machine.txt"

ENVS=(256 1024 4096 16384)

echo "=== ours: MuJoCo Warp ==="
conda activate mjx-warp
# Assert on device PLATFORM: a wedged GPU makes jax fall back to CPU silently.
python -c "
import jax
gpus = [x for x in jax.devices() if x.platform == 'gpu']
assert gpus, 'ABORT: no GPU -- jax fell back to CPU. Resubmit (another node).'
print('PASS:', gpus)
" || { echo "=== GPU preflight FAILED ==="; exit 1; }
# Warp allocates its own buffers outside XLA's pool.
# JAX's default matmul precision (TF32 on a 3090), as mjx-safety-gym runs: this
# repo otherwise sets float32 "highest" on import (mjx_safety_gym/numerics.py).
JAX_DEFAULT_MATMUL_PRECISION=default XLA_PYTHON_CLIENT_MEM_FRACTION=0.6 python scripts/bench/bench_morphosafety.py \
  --task pointgoal2 --impl warp --envs "${ENVS[@]}" --njmax "$NJMAX" --out "$OUT" \
  2>&1 | tee "$REPO/logs/bench/warp_run.log"
# Line-search warnings are expected (the solver is capped at 6/8 for both GPU
# systems); a constraint or contact overflow means dropped physics.
if grep -qE 'n(efc|acon) overflow' "$REPO/logs/bench/warp_run.log"; then
  echo "=== MuJoCo Warp OVERFLOWED (see logs/bench/warp_run.log): these rows are invalid, raise NJMAX ==="
  exit 1
fi
conda deactivate

# Each env's own interpreter, isolated (-I, from /tmp): mjx-safety-gym's package
# is also called mjx_safety_gym, and this repo's must not shadow it.
if [ "$ONLY" != ours ]; then
  echo "=== mjx-safety-gym 0.1.6: MJX-JAX ==="
  (cd /tmp && "$BASE/envs/mjxsg/bin/python" -I "$REPO/scripts/bench/bench_mjxsg.py" \
     --envs "${ENVS[@]}" --out "$OUT")
fi

echo "=== done: $(wc -l < "$OUT") results in $OUT ==="
