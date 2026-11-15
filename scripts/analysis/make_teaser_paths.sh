#!/bin/bash
# The paper's headline figure, end to end (2026-10-27): the standard ant and
# two evolved ants on the SAME random hazard field, from straight above, one
# strip each with the torso's dotted path and a red cross where a foot entered
# a hazard (scripts/analysis/teaser_paths.py).
#
#   bash scripts/analysis/make_teaser_paths.sh
#
# Runs (override with RUNS="..."; the standard ant first):
#   nom_s0       standard ant, the median of its three training seeds by cost (13.1)
#   cd_speed_s2  speed-ranked co-design, the median seed (5.3)
#   cd_ff_s1     feasibility-first co-design, the ball-shaped body (its best
#                seed by cost, 2.5)
# The layout is the most TYPICAL one, not the most flattering:
# of the layouts every ant crossed AND where the ball ant threads a tight gap that
# the standard ant steps into, the one where each ant's hazard entries are closest
# to its own mean. Pin another with SEED=<n> (best.json still names the gap).
#
# Steps: 100 track-only rollouts per run (skipped if search50_<run> exists), the
# layout choice, a full export of that layout at every physics step (so no
# entry is missed between frames), one top-down Cycles still of each run's last
# frame, and the figure in results/figures/teaser_paths.png (docs/teaser.png).
#
# Needs the three runs trained (experiments/), and Blender 4.5 as a Python module
# (`pip install bpy`) for the path-traced stills: point BLENDER at its Python.
set -eu
cd "$(dirname "$0")/../.."
PY="${PY:-python}"
BLENDER="${BLENDER:-$HOME/miniconda3/envs/blender/bin/python}"
C=checkpoints
read -r -a RUN_LIST <<< "${RUNS:-nom_s0 cd_speed_s2 cd_ff_s1}"
SEEDS="${SEEDS:-$(seq 0 99 | tr '\n' ' ')}"
REGION="-5.7 6.7 -1.05 1.05"  # the start line at x = -5 to past the finish at x = 6; corridor |y| <= 1
RES=3720x630                 # the region's aspect ratio, 300 px per metre
D=renders/teaser/paths
mkdir -p "$D"

design() { case "$1" in nom_*) ;; *) echo "--design_from $C/$1" ;; esac; }
# --every 1: entries are counted at every physics step, as in the final export;
# at 25 fps brief contacts fall between frames (undercounting the fast ant most).
for r in "${RUN_LIST[@]}"; do
  [ -d "$D/search50_$r" ] && continue
  JAX_PLATFORMS=cpu $PY scripts/export_usd.py --checkpoint "$C/$r" $(design "$r") --hazard_placement random \
    --track_only --every 1 --seeds $SEEDS --seconds 50 --out "$D/search50_$r" 2>&1 | grep '^seed' | cut -c1-90 || true
done
if [ -z "${SEED:-}" ]; then
  $PY scripts/analysis/teaser_paths.py search "${RUN_LIST[@]/#/$D/search50_}" --json "$D/best.json"
  SEED=$($PY -c "import json; print(json.load(open('$D/best.json'))['seed'])")
fi
echo "=== layout $SEED"

# Blender's own X11 libraries, from the environment it lives in.
export LD_LIBRARY_PATH="$(dirname "$(dirname "$BLENDER")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for r in "${RUN_LIST[@]}"; do
  JAX_PLATFORMS=cpu $PY scripts/export_usd.py --checkpoint "$C/$r" $(design "$r") \
    --hazard_placement random --seed "$SEED" --seconds 50 --every 1 --out "$D/$r" 2>&1 | tail -1
  rm -f "${D:?}/${r:?}"/still_overview_*.png
  last=$($PY -c "import json; print(json.load(open('$D/$r/hazard_contacts.json'))['frames'] - 1)")
  $BLENDER scripts/render_cycles.py --run "$D/$r" --still "$last" --overview $REGION --ground light \
    --res $RES --samples 128 2>&1 | grep -i 'wrote\|error' || true
done
# No ring around the gap; compose --highlight I J draws one.
$PY scripts/analysis/teaser_paths.py compose "${RUN_LIST[@]/#/$D/}" --region $REGION \
  --out results/figures/teaser_paths.png
