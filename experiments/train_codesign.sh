#!/bin/bash
# Co-design of body and controller (runs cd_<variant>_s<SEED>). 2B steps, about
# 2.8 h on an RTX 3090. Variants:
#   speed  speed ranking of designs, PPO-Lagrangian controller   (cd_speed_*)
#   ff     feasibility-first ranking, PPO-Lagrangian controller  (cd_ff_*)
#   unc    speed ranking, unconstrained PPO (no safety)          (cd_unc_*)
#
#   bash experiments/train_codesign.sh speed|ff|unc SEED
source "$(dirname "$0")/common.sh"
VARIANT="${1:?usage: train_codesign.sh speed|ff|unc SEED}"
SEED="${2:?usage: train_codesign.sh speed|ff|unc SEED}"
case "$VARIANT" in
  speed) RANKING=objective;         PENALIZER=ppo_lagrangian ;;
  ff)    RANKING=feasibility_first; PENALIZER=ppo_lagrangian ;;
  unc)   RANKING=objective;         PENALIZER=none ;;
  *) echo "variant must be speed, ff or unc"; exit 1 ;;
esac
codesign "${RUN_NAME:-cd_${VARIANT}_s$SEED}" "$SEED" "$RANKING" "$PENALIZER"
