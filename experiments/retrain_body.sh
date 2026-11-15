#!/bin/bash
# A co-design run's evolved body, retrained from scratch with PPO-Lagrangian
# exactly like the standard ant (runs fx_<RUN>): separates the body from the
# extra training a co-design run gets. 300M steps, about 20 min on an RTX 3090.
#
#   bash experiments/retrain_body.sh RUN SEED      e.g. retrain_body.sh cd_speed_s0 0
source "$(dirname "$0")/common.sh"
RUN="${1:?usage: retrain_body.sh RUN SEED}"
SEED="${2:?usage: retrain_body.sh RUN SEED}"
[ "${DRY_RUN:-0}" = 1 ] || [ -d "$CKPT_ROOT/$RUN" ] || { echo "no run $CKPT_ROOT/$RUN: train it first"; exit 1; }
single_body "${RUN_NAME:-fx_$RUN}" "$SEED" --body_from "$CKPT_ROOT/$RUN"
