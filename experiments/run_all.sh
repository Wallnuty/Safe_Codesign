#!/bin/bash
# Every run behind the paper's results, then its evaluation: three seeds each of
# the standard ant, the three co-design variants, and the three evolved bodies
# retrained. 21 runs, about 30 h on one RTX 3090 (9 x 2.8 h + 12 x 20 min of
# training, 21 x 6 min of evaluation).
# Runs that already have an evaluation are skipped, so it can be re-started.
#
#   bash experiments/run_all.sh
#   python scripts/analysis/overnight_report.py --root logs/paper --out logs/paper/figures
source "$(dirname "$0")/common.sh"
D="$(dirname "$0")"
done_() { [ "${DRY_RUN:-0}" != 1 ] && [ -f "$LOG_ROOT/eval/$1.json" ]; }
for seed in 0 1 2; do
  done_ "nom_s$seed" || { bash "$D/train_standard.sh" "$seed" && bash "$D/evaluate.sh" "nom_s$seed"; }
  for variant in speed ff unc; do
    cd_run="cd_${variant}_s$seed"
    done_ "$cd_run" || { bash "$D/train_codesign.sh" "$variant" "$seed" && bash "$D/evaluate.sh" "$cd_run"; }
    done_ "fx_$cd_run" || { bash "$D/retrain_body.sh" "$cd_run" "$seed" && bash "$D/evaluate.sh" "fx_$cd_run"; }
  done
done
echo "=== all runs evaluated; tables and figures:"
echo "    $PY scripts/analysis/overnight_report.py --root $LOG_ROOT --out $LOG_ROOT/figures"
