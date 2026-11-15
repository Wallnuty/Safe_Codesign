#!/bin/bash
# Safety-Gymnasium 1.0.0 (CPU MuJoCo) on PointGoal2: the CPU row of the paper's
# throughput table (Appendix A). The GPU rows (ours, mjx-safety-gym) come from
# scripts/bench/bench_morphosafety.py and bench_mjxsg.py; see the README.
#
#   bash scripts/bench/run_sg.sh [OUT_DIR]
#
# OUT_DIR (default results/bench) receives sg_laptop.jsonl and machine_laptop.txt
# next to the GPU rows, where scripts/analysis/overnight_report.py reads every *.jsonl.
#
# WORKERS (env SG_WORKERS, default 8) caps the vector rows' processes. Each
# Safety-Gymnasium worker takes ~0.64 GB (measured 2026-10-25: 4 workers + the
# main process used 3.2 GB), and one per CPU (20) needs ~13 GB: on this 10 GB
# machine that ran out of memory. 8 peaks near 6 GB.
#
# Close everything else first. Takes a few minutes; the first run also creates
# the conda env `sg`
# (python 3.10: safety-gymnasium pins pygame 2.1.0, which has no 3.11 wheel).
set -eu
cd "$(dirname "$0")/../.."
REPO="$PWD"
DIR="${1:-$REPO/results/bench}"
mkdir -p "$DIR"
source ~/miniconda3/etc/profile.d/conda.sh
if ! conda env list | grep -qE '^sg\s'; then
  conda create -y -q -n sg python=3.10
  conda run -n sg pip install -q --no-cache-dir "safety-gymnasium==1.0.0"
fi
PY="$(conda info --base)/envs/sg/bin/python"
{
  echo "date: $(date -u +%FT%TZ)  host: $(hostname)"
  lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket'
  echo "affinity cpus: $(python3 -c 'import os; print(len(os.sched_getaffinity(0)))')"
  free -g | head -2
} > "$DIR/machine_laptop.txt" 2>&1
cat "$DIR/machine_laptop.txt"
for phys in matched native; do
  for mode in single vector; do
    (cd /tmp && "$PY" -I "$REPO/scripts/bench/bench_sg.py" \
       --task pointgoal2 --physics $phys --mode $mode --num_envs "${SG_WORKERS:-8}" \
       --out "$DIR/sg_laptop.jsonl")
  done
done
echo "=== done: $(wc -l < "$DIR/sg_laptop.jsonl") results in $DIR/sg_laptop.jsonl ==="
