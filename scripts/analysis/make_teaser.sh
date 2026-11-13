#!/bin/bash
# The paper's headline images, end to end (user's spec, 2026-10-25): the two
# ants side by side AT THE SAME DISTANCE along the corridor, each panel with
# its own clock (time taken to get there), both rendered from one camera.
#
#   bash scripts/analysis/make_teaser.sh top      # fixed lattice: the evolved ant walks over
#                                                 # a hazard the standard ant goes around
#   bash scripts/analysis/make_teaser.sh bottom   # random field: the evolved ant threads a tight
#                                                 # gap, the standard ant takes another route
#
# The bottom default is the ball-shaped feasibility-first body (cd_ff_s1: shortest
# legs in the box, 41 kg), the user's pick on 2026-10-25.
#
# Steps: 40 quick rollouts of each ant (export_usd.py --track_only --seeds), the
# best same-distance pair (teaser.py search), a full USD export of that pair,
# two Cycles stills from one pinned camera (render_cycles.py --pin), and the
# composed image in paper/gecco_draft/figures/. Run names are checkpoint dirs
# under checkpoints/cluster; override with EVO=... STD=... SEEDS="...".
# Defaults: top uses the lattice-trained runs of cluster/headline_and_bench.sbatch.
set -eu
cd "$(dirname "$0")/../.."
WHICH="${1:?usage: make_teaser.sh top|bottom}"
PY=~/miniconda3/envs/mjx-warp/bin/python
BLENDER=~/miniconda3/envs/blender/bin/python
C=checkpoints/cluster
SEEDS="${SEEDS:-$(seq 0 39 | tr '\n' ' ')}"
case "$WHICH" in
  top)    EVO="${EVO:-lat_cd_speed_s0}"; STD="${STD:-lat_nom_s0}"; PLACE=lattice; MODE=over
          LABEL="Evolved ant, speed ranking"; OUT=teaser_lattice ;;
  bottom) EVO="${EVO:-cd_ff_s1}"; STD="${STD:-nom_s0}"; PLACE=random; MODE=between
          LABEL="Evolved ant, feasibility first"; OUT=teaser_random ;;
  *) echo "usage: make_teaser.sh top|bottom"; exit 1 ;;
esac
D="renders/teaser/$WHICH"
mkdir -p "$D"

for r in "$EVO" "$STD"; do
  [ -d "$D/search_$r" ] && continue
  extra=""; [ "$r" = "$EVO" ] && extra="--design_from $C/$r"
  echo "=== $r: ${PLACE} rollouts for seeds $SEEDS"
  JAX_PLATFORMS=cpu $PY scripts/export_usd.py --checkpoint "$C/$r" $extra --hazard_placement $PLACE \
    --track_only --seeds $SEEDS --seconds 50 --out "$D/search_$r" 2>&1 | grep '^seed' | cut -c1-70 || true
done
$PY scripts/analysis/teaser.py search "$D/search_$EVO" "$D/search_$STD" --mode $MODE --json "$D/best.json"
read -r ES SS FE FS TE TS PINX PINY < <($PY -c "
import json; b = json.load(open('$D/best.json'))
print(b['evolved'][4:], b['standard'][4:], b['evolved_frame'], b['standard_frame'],
      b['evolved_time'], b['standard_time'], *b['pin'])")
echo "=== chosen: $EVO seed $ES frame $FE ($TE s) vs $STD seed $SS frame $FS ($TS s), camera at $PINX $PINY"
# Export only as far as the chosen frames (+1 s): a slow ant's full 50 s scene is mostly unused.
SECS=$($PY -c "print(int(max($TE, $TS)) + 2)")

JAX_PLATFORMS=cpu $PY scripts/export_usd.py --checkpoint "$C/$EVO" --design_from "$C/$EVO" \
  --hazard_placement $PLACE --seed "$ES" --seconds "$SECS" --out "$D/evolved" 2>&1 | tail -1
JAX_PLATFORMS=cpu $PY scripts/export_usd.py --checkpoint "$C/$STD" \
  --hazard_placement $PLACE --seed "$SS" --seconds "$SECS" --out "$D/standard" 2>&1 | tail -1
export LD_LIBRARY_PATH="$HOME/miniconda3/envs/blender/lib"
for side in "evolved $FE" "standard $FS"; do
  set -- $side
  $BLENDER scripts/render_cycles.py --run "$D/$1" --still "$2" --pin "$PINX" "$PINY" \
    --res 1600x900 --samples 128 2>&1 | grep -i 'wrote\|error' || true
done
pin=$(printf "_pin%+.2f%+.2f" "$PINX" "$PINY")
$PY scripts/analysis/teaser.py compose "$D/standard/still_behind_${FS}${pin}.png" \
  "$D/evolved/still_behind_${FE}${pin}.png" --labels "Standard ant" "$LABEL" \
  --times "$TS" "$TE" --width 2400 --crop 0.15 1.0 --out "paper/gecco_draft/figures/$OUT.png"
